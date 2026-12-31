// Keep the same reduction order and depth-32 path stride as the 32-row verifier.
// Only this diagnostic binary offers alternate row counts.
#include "../matrix.cu"

template <int M>
static int one(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
               const unsigned *sw, half *y, int n, int k, float alpha) {
    // A wider tile amortizes the K reduction. Limit unrolling at
    // 64 slots to reduce pressure on the register file.
    constexpr int N = 32;
    constexpr int Q = M == 48 ? 2 : 4;
    constexpr int O = M == 48 ? 4 : 2;
    constexpr int Down = M == 48 ? 4 : (M == 64 ? 1 : 2);
    if (n == 6144 && k == 4096)
        distributed<16, 4096, Q, M><<<n / 16, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if (n == 4096 && k == 4096)
        distributed<N, 4096, O, M><<<n / N, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if (n == 4096 && k == 12288)
        distributed<N, 12288, Down, M><<<n / N, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if ((k == 1536 && n == 151936) || (k == 20480 && n == 4096))
        product<M, 16, 8, 1, true><<<n / 16, 256, 0, s>>>(x, sx, w, sw, y, n, k, alpha);
    else if (k == 4096 && n == 10240)
        product<M, 16, 4, 1, true><<<n / 16, 128, 0, s>>>(x, sx, w, sw, y, n, k, alpha);
    else
        return -1;
    return cudaGetLastError();
}

#define CHOOSE(OP)                  \
    do {                            \
        switch (rows) {             \
        case 16: OP(16); break;     \
        case 32: OP(32); break;     \
        case 48: OP(48); break;     \
        case 64: OP(64); break;     \
        default: return -1;         \
        }                           \
    } while (0)

extern "C" int linear_rows(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                           const unsigned *sw, half *y, int rows, int n, int k, float alpha) {
    if (!(alpha > 0))
        return -1;
#define LINEAR(M) return one<M>(s, x, sx, w, sw, y, n, k, alpha)
    CHOOSE(LINEAR);
#undef LINEAR
}

extern "C" int gate_rows(int rows, cudaStream_t s, const uint4 *x, const unsigned *sx,
                         const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                         float inv, float alpha) {
    if (!(alpha > 0 && inv > 0))
        return -1;
#define GATE(M) fused_mlp<M><<<12288 / 16, 64, 0, s>>>(x, sx, w, sw, bits, scales, inv, alpha)
    CHOOSE(GATE);
#undef GATE
    return cudaGetLastError();
}

extern "C" int tree_rows(int rows, cudaStream_t s, const half *q, const half *k, const half *v,
                         const int64_t *pos, const int64_t *tree, const int *path, unsigned *bits,
                         uint8_t *scales, float inv, int paired) {
    if (!paired || !path || !(inv > 0))
        return -1;
#define ATTEND(M) verifier::attend<2, M><<<4 * M, 32 * verifier::W, 0, s>>>(q, k, v, pos, tree, path, bits, scales, inv)
    CHOOSE(ATTEND);
#undef ATTEND
    return cudaGetLastError();
}

// Arbitrary prompt length, row-major E2M1 for the scaled_mm control.
// Prefill and decode share the encoder, RMS and gate arithmetic.
extern "C" int scaled_pack(cudaStream_t s, const Block<half> *x, const Block<half> *weight,
                           unsigned *bits, uint8_t *scales, int m, int k, int gate, float inv,
                           int refine) {
    if (!(inv > 0.f) || m < 1 || m > 32768 || k != (gate ? 12288 : 4096))
        return -1;
    if (weight) {
        if (gate)
            return -1;
        if (refine)
            normalize<false, half, true, true><<<m, 256, 0, s>>>(x, nullptr, weight, nullptr,
                                                                 bits, scales, inv);
        else
            normalize<false, half, false, true><<<m, 256, 0, s>>>(x, nullptr, weight, nullptr,
                                                                  bits, scales, inv);
    } else if (gate) {
        if (refine)
            silu_mul<true, true><<<6 * m, 128, 0, s>>>(x, bits, scales, inv);
        else
            silu_mul<false, true><<<6 * m, 128, 0, s>>>(x, bits, scales, inv);
    } else {
        if (refine)
            return -1;
        int count = m * (k / 16);
        pack<false, true><<<count / 128, 128, 0, s>>>(x, bits, scales, k, count, inv);
    }
    return cudaGetLastError();
}

// For a long context, put two node pairs reading the same prefix stripe
// in the same block. They share the L1 cache but keep distinct paths and
// accumulators. Each block now owns just one of the four stripes, so the
// merge needs a second launch. Short requests use the original kernel.
namespace verifier {
struct alignas(128) Part {
    float4 values[256];
    float4 stats[4];
};
static_assert(sizeof(Part) == 264 * sizeof(float4));

template <int Buffers, int Pairs>
__global__ void grouped(const half *q, const half *k, const half *v, const ID *pos, const ID *tree,
                        const int *path, Part *output) {
    __shared__ uint4 tiles[Pairs][Buffers][256];
    int group = blockIdx.x / W, slice = blockIdx.x % W;
    int local = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = ((group / 8) * Pairs + local) * 2, h = group % 8;
    float4 accum[8] = {};
    auto state = stripe<2, 32, true, true, true>(
        q, k, v, pos, tree, path, row, h, slice, tiles[local], accum);
    auto &part = output[(row / 2 * 8 + h) * W + slice];
    if (lane < 4)
        part.stats[lane] = state;
#pragma unroll
    for (int d = 0; d < 8; d++)
        part.values[d * 32 + lane] = accum[d];
}

__global__ void regroup(const Part *input, unsigned *bits, uint8_t *scales, float inv) {
    __shared__ __align__(16) half packed[1024];
    auto part = input + blockIdx.x * W;
    auto moments = [&](int j, int i) { return part[j].stats[i]; };
    auto values = [&](int j, int i) { return part[j].values[i]; };
    merge<2, 256>(moments, values, packed, bits, scales, inv, blockIdx.x / 8 * 2, blockIdx.x % 8);
}
} // namespace verifier

template <int Buffers, int Pairs>
static int pack_groups(cudaStream_t stream, const half *q, const half *k, const half *v,
                       const int64_t *pos, const int64_t *tree, const int *path, unsigned *bits,
                       uint8_t *scales, float inv, verifier::Part *scratch) {
    if (!(inv > 0) || !scratch || reinterpret_cast<uintptr_t>(scratch) % 128)
        return -1;
    constexpr int groups = 16 * 8 * verifier::W / Pairs;
    verifier::grouped<Buffers, Pairs><<<groups, 32 * Pairs, 0, stream>>>(
        q, k, v, pos, tree, path, scratch);
    if (auto error = cudaGetLastError())
        return error;
    verifier::regroup<<<128, 256, 0, stream>>>(scratch, bits, scales, inv);
    return cudaGetLastError();
}

extern "C" int grouped_pack(cudaStream_t stream, const half *q, const half *k, const half *v,
                            const int64_t *pos, const int64_t *tree, const int *path, unsigned *bits,
                            uint8_t *scales, float inv, verifier::Part *scratch) {
    return pack_groups<2, 2>(stream, q, k, v, pos, tree, path, bits, scales, inv, scratch);
}

// Four warps reuse the same prefix in L1. Each warp keeps the next key
// and value in flight while it processes the current 16-row tile.
extern "C" int prefetched_pack(cudaStream_t stream, const half *q, const half *k, const half *v,
                               const int64_t *pos, const int64_t *tree, const int *path,
                               unsigned *bits, uint8_t *scales, float inv, verifier::Part *scratch) {
    return pack_groups<3, 4>(stream, q, k, v, pos, tree, path, bits, scales, inv, scratch);
}

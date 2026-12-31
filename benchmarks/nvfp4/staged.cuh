// Fixed 32-row Qwen schedule. CUDA may start a consumer once all producer
// blocks have issued a trigger. Consumers wait for the preceding grid
// before reading its output. They may read weights or older residuals first.
// Rotation -> attention is a regular stream dependency. Each pass starts
// with a cached QKV lookup, which is also an ordinary producer.
// A runtime that serializes the launches still computes the same result.
namespace staged {
template <class Kernel, class... Args>
int launch(cudaStream_t stream, unsigned blocks, unsigned threads, Kernel kernel, Args... args) {
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(threads);
    cfg.attrs = &dependency;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <int N, int K, int Unroll, class Scales>
__global__ void product(const uint4 *x, const unsigned *sx, const uint4 *w, Scales sw, half *y,
                        int n, float alpha) {
    distributed_impl<N, K, Unroll, 32, true>(x, sx, w, sw, y, n, alpha);
}

} // namespace staged

template <class Scales, bool Refine = true>
__global__ void fused_mlp_staged(const uint4 *x, const unsigned *sx, const uint4 *w, Scales sw,
                                 unsigned *bits, uint8_t *scales, float inv, float alpha) {
    fused_mlp_impl<32, Refine, true>(x, sx, w, sw, bits, scales, inv, alpha);
}

// Change only how the staged Qwen MLP reads compact projections.
// Weights use [stripe, block, column, tile]. The two scale words for
// those columns are already packed together, so omit the column index.
struct StripedMLP : PreloadedPair {
    const unsigned *scales;

    template <bool Gate>
    __device__ __forceinline__ void fetch(const uint4 *w, int, int z, int lane,
                                          uint4 (&bits)[2], uint2 (&factors)[2]) const {
        constexpr int width = Gate ? 32 : 8, blocks = Gate ? 768 : 128;
        int block = blockIdx.x, tile = z % width;
        int stripe = (z / width) * blocks + block;
        int pos = stripe * width + tile;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int index = ((stripe * 2 + j) * width + tile) * 32 + lane;
            bits[j] = once<true>(w + index);
        }
        PackedScales{scales}.read_pair<Gate>(factors, pos, lane / 4);
    }
};

extern "C" int striped_gate(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                            const unsigned *sw, unsigned *bits, uint8_t *scales, float inv,
                            float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    return staged::launch(s, 768, 64, fused_mlp_staged<StripedMLP>, x, sx, w, StripedMLP{{}, sw},
                          bits, scales, inv, alpha);
}

extern "C" int striped_mlp_down(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                                const unsigned *sw, half *y, int m, int n, int k, float alpha) {
    if (m != 32 || n != 4096 || k != 12288 || !(alpha > 0))
        return -1;
    return staged::launch(s, 128, 256, staged::product<32, 12288, 12, StripedMLP>, x, sx, w,
                          StripedMLP{{}, sw}, y, n, alpha);
}

extern "C" int staged_norm(int qkv, cudaStream_t stream, const Block<half> *x, const Block<half> *r,
                           const Block<half> *w, Block<half> *sum, unsigned *bits, uint8_t *scales,
                           float inv, const char *data) {
    if (!r || !data || !(inv > 0) || (qkv != 0 && qkv != 1))
        return -1;
    auto op = qkv ? normalize<true, half, false, false, Prefetch::QKV, true>
                  : normalize<true, half, true, false, Prefetch::StripedGate, true>;
    return staged::launch(stream, 32, 256, op, x, r, w, sum, bits, scales, inv, data);
}

// DSpine uses BF16 residuals and skips the verifier's activation scale refinement.
// Its QKV follows a bridge. Only the gate input adds an FP16 projection result.
extern "C" int staged_draft_norm(int qkv, cudaStream_t stream, const Block<__nv_bfloat16> *x,
                                 const Block<half> *r, const Block<__nv_bfloat16> *w,
                                 Block<__nv_bfloat16> *sum, unsigned *bits, uint8_t *scales,
                                 float inv, const char *data) {
    if (!data || !(inv > 0) || (qkv != 0 && qkv != 1) || (qkv == 0) != bool(r))
        return -1;
    auto op = qkv ? normalize<false, __nv_bfloat16, false, false, Prefetch::QKV, true>
                  : normalize<true, __nv_bfloat16, false, false, Prefetch::Gate, true>;
    return staged::launch(stream, 32, 256, op, x, r, w, sum, bits, scales, inv, data);
}

extern "C" int staged_project(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                              const uint4 *w, const unsigned *sw, half *y, int m, int n, int k,
                              float alpha) {
    if (m != 32 || !(alpha > 0))
        return -1;
    using staged::launch;
    if (n == 6144 && k == 4096) {
        if (compact)
            return launch(s, 384, 256, staged::product<16, 4096, 4, PackedScales>, x, sx, w,
                          PackedScales{sw}, y, n, alpha);
        return launch(s, 384, 256, staged::product<16, 4096, 4, const unsigned *>, x, sx, w, sw, y,
                      n, alpha);
    }
    if (n == 4096 && k == 4096) {
        if (compact)
            return launch(s, 128, 256, staged::product<32, 4096, 8, PackedScales>, x, sx, w,
                          PackedScales{sw}, y, n, alpha);
        return launch(s, 128, 256, staged::product<32, 4096, 2, const unsigned *>, x, sx, w, sw, y,
                      n, alpha);
    }
    if (n == 4096 && k == 12288) {
        if (compact)
            return launch(s, 128, 256, staged::product<32, 12288, 8, StripedDown>, x, sx, w,
                          StripedDown{sw}, y, n, alpha);
        return launch(s, 128, 256, staged::product<32, 12288, 2, const unsigned *>, x, sx, w, sw, y,
                      n, alpha);
    }
    return -1;
}

// Preserve the reduction order while changing how far the compiler
// unrolls the compact QKV loop in Qwen and in DSpine.
extern "C" int tuned_qkv(int draft, cudaStream_t s, const uint4 *x, const unsigned *sx,
                         const uint4 *w, const unsigned *sw, half *y, int m, int n, int k,
                         float alpha) {
    if (m != 32 || n != 6144 || k != 4096 || !(alpha > 0) || (draft != 0 && draft != 1))
        return -1;
    auto op = draft ? staged::product<16, 4096, 1, PackedScales>
                    : staged::product<16, 4096, 8, PackedScales>;
    return staged::launch(s, 384, 256, op, x, sx, w, PackedScales{sw}, y, n, alpha);
}

template <bool Refine>
int launch_gate(int compact, cudaStream_t stream, const uint4 *x, const unsigned *sx, const uint4 *w,
                const unsigned *sw, unsigned *bits, uint8_t *scales, float inv, float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    if (compact)
        return staged::launch(stream, 768, 64, fused_mlp_staged<PackedScales, Refine>, x, sx, w,
                              PackedScales{sw}, bits, scales, inv, alpha);
    return staged::launch(stream, 768, 64, fused_mlp_staged<const unsigned *, Refine>, x, sx, w, sw,
                          bits, scales, inv, alpha);
}

extern "C" int staged_gate(int compact, cudaStream_t stream, const uint4 *x, const unsigned *sx,
                           const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                           float inv, float alpha) {
    return launch_gate<true>(compact, stream, x, sx, w, sw, bits, scales, inv, alpha);
}

extern "C" int staged_draft_gate(int compact, cudaStream_t stream, const uint4 *x, const unsigned *sx,
                                 const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                                 float inv, float alpha) {
    return launch_gate<false>(compact, stream, x, sx, w, sw, bits, scales, inv, alpha);
}

extern "C" int staged_rotary(cudaStream_t stream, const verifier::Four *x, const verifier::Four *qs,
                             const verifier::Four *ks, const verifier::Four *cosine,
                             const verifier::Four *sine, const int64_t *pos, verifier::Four *q,
                             verifier::Four *k, verifier::Four *v, const char *out) {
    if (!out)
        return -1;
    return staged::launch(stream, 96, 512, verifier::rotary<true, true, verifier::Four, verifier::Four>,
                          x, qs, ks, cosine, sine, pos, q, k, v, out);
}

extern "C" int staged_attention(cudaStream_t stream, const half *q, const half *k, const half *v,
                                const int64_t *pos, const int64_t *tree, const int *path,
                                unsigned *bits, uint8_t *scales, float inv, const char *out) {
    if (!out || !(inv > 0))
        return -1;
    verifier::attend<2, 32, true, true, true>
        <<<128, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, path, bits, scales, inv, out);
    return cudaGetLastError();
}

extern "C" int match_paths(cudaStream_t stream, const int64_t *tree, const int64_t *pos, int *plan) {
    verifier::match_paths<<<33, 32, 0, stream>>>(tree, pos, plan);
    return cudaGetLastError();
}

extern "C" int matched_attention(cudaStream_t stream, const half *q, const half *k, const half *v,
                                 const int64_t *pos, const int64_t *tree, const int *plan,
                                 unsigned *bits, uint8_t *scales, float inv, const char *out) {
    if (!out || !plan || !(inv > 0))
        return -1;
    verifier::attend<2, 32, true, true, true, true>
        <<<128, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, plan, bits, scales, inv, out);
    return cudaGetLastError();
}

// DSpine's 32 rows form one causal chain. Two queries can always
// share their keys and values. Each query masks its own future.
namespace draft {
// These five states were produced on separate layers. Interleave their
// packed tiles directly, avoiding an intermediate 32 by 20480 FP16 copy.
using State = Block<half>;
__global__ void gather(const State *a, const State *b, const State *c, const State *d,
                       const State *e, unsigned *bits, uint8_t *scales, float inv) {
    int part = blockIdx.x % 5, row = blockIdx.x / 5;
    int tile = threadIdx.x;
    cudaTriggerProgrammaticLaunchCompletion();
    const auto *src = part == 0 ? a : part == 1 ? b : part == 2 ? c : part == 3 ? d : e;
    encode<false>(src[256 * row + tile], bits, scales, row, 256 * part + tile, 20480, inv);
}

__global__ void pack_state(const Block<__nv_bfloat16> *input, unsigned *bits, uint8_t *scales,
                           float inv) {
    int tile = blockIdx.x * blockDim.x + threadIdx.x;
    cudaTriggerProgrammaticLaunchCompletion();
    encode<false>(input[tile], bits, scales, tile / 256, tile % 256, 4096, inv);
}

template <int N, int K, int Warps>
__global__ void features(const uint4 *x, const unsigned *sx, const uint4 *w, const unsigned *sw,
                         half *y, float alpha) {
    distributed_impl<16, K, 4, 32, true, Warps>(x, sx, w, sw, y, N, alpha);
}

constexpr int AttentionWarps = 8;
__global__ void attend(const __nv_bfloat16 *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v,
                       const int64_t *pos, unsigned *bits, uint8_t *scales, float inv,
                       const char *out) {
    verifier::attention<2, 32, true, true, true, false, AttentionWarps>(
        q, k, v, pos, nullptr, nullptr, bits, scales, inv, out);
}
} // namespace draft

extern "C" int draft_features(cudaStream_t s, const draft::State *a, const draft::State *b,
                              const draft::State *c, const draft::State *d, const draft::State *e,
                              unsigned *x, unsigned *sx, const uint4 *w, const unsigned *sw, half *y,
                              float inv, float alpha) {
    draft::gather<<<160, 256, 0, s>>>(a, b, c, d, e, x, reinterpret_cast<uint8_t *>(sx), inv);
    if (auto err = cudaGetLastError())
        return err;
    return staged::launch(s, 256, 256, draft::features<4096, 20480, 8>,
                          reinterpret_cast<const uint4 *>(x), sx, w, sw, y, alpha);
}

extern "C" int draft_cache(cudaStream_t s, const Block<__nv_bfloat16> *state, unsigned *x,
                           unsigned *sx, const uint4 *w, const unsigned *sw, half *y, float inv,
                           float alpha) {
    draft::pack_state<<<64, 128, 0, s>>>(state, x, reinterpret_cast<uint8_t *>(sx), inv);
    if (auto err = cudaGetLastError())
        return err;
    return staged::launch(s, 640, 128, draft::features<10240, 4096, 4>,
                          reinterpret_cast<const uint4 *>(x), sx, w, sw, y, alpha);
}

extern "C" int draft_rotary(cudaStream_t stream, const void *input, const verifier::DraftFour *qs,
                            const verifier::DraftFour *ks, const verifier::DraftFour *cosine,
                            const verifier::DraftFour *sine, const int64_t *pos, verifier::DraftFour *q,
                            verifier::DraftFour *k, verifier::DraftFour *v, const char *out, int bf16) {
    if (!out || (bf16 != 0 && bf16 != 1))
        return -1;
    using BF = verifier::DraftFour;
    using FP = verifier::Four;
    if (bf16)
        return staged::launch(stream, 192, 256, verifier::rotary<true, true, BF, BF>,
                              static_cast<const BF *>(input), qs, ks, cosine, sine, pos, q, k, v, out);
    return staged::launch(stream, 192, 256, verifier::rotary<true, true, FP, BF>,
                          static_cast<const FP *>(input), qs, ks, cosine, sine, pos, q, k, v, out);
}

extern "C" int draft_attention(cudaStream_t stream, const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                               const __nv_bfloat16 *v, const int64_t *pos, unsigned *bits,
                               uint8_t *scales, float inv, const char *out) {
    if (!out || !(inv > 0))
        return -1;
    draft::attend<<<128, 32 * draft::AttentionWarps, 0, stream>>>(
        q, k, v, pos, bits, scales, inv, out);
    return cudaGetLastError();
}

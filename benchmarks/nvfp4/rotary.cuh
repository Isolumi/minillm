// 32 Qwen or DSpine rows, each with 32 query, 8 key and 8 value heads.
// A warp handles a complete 128-element head. Two lanes 16 apart
// hold the two halves that RoPE pairs. Values bypass normalization.
namespace verifier {
template <class Pair> struct alignas(8) Fragment {
    Pair lo, hi;
};
using Four = Fragment<half2>;
using DraftFour = Fragment<__nv_bfloat162>;

__device__ __forceinline__ float2 widen(half2 v) { return __half22float2(v); }
__device__ __forceinline__ float2 widen(__nv_bfloat162 v) { return __bfloat1622float2(v); }

__device__ __forceinline__ half2 normalized(half2 a, float inverse, half2 scale) {
    float2 f = __half22float2(a);
    return __hmul2_rn(__floats2half2_rn(f.x * inverse, f.y * inverse), scale);
}

__device__ __forceinline__ __nv_bfloat162 normalized(__nv_bfloat162 a, float inverse,
                                                      __nv_bfloat162 scale) {
    float2 f = widen(a);
    return __hmul2_rn(__floats2bfloat162_rn(f.x * inverse, f.y * inverse), scale);
}

template <class Pair>
__device__ __forceinline__ Pair rotate(Pair x, Pair cosine, Pair sine, int lane) {
    Pair peer = __shfl_xor_sync(~0u, x, 16);
    if (lane < 16)
        peer = __hneg2(peer);
    // Keep the two products rounded separately, as in the Triton kernel.
    return __hadd2_rn(__hmul2_rn(x, cosine), __hmul2_rn(peer, sine));
}

template <bool Preview, bool Staged = false, class In = Four, class Out = Four>
__global__ void rotary(const In *input, const Out *qs, const Out *ks, const Out *cosine,
                       const Out *sine, const int64_t *pos, Out *q, Out *k, Out *v, const char *out) {
    constexpr bool draft = std::is_same_v<Out, DraftFour>;
    if constexpr (Preview) {
        // Qwen requests the first MiB. DSpine requests the fifth, as
        // its attention kernel will request the first four MiB.
        unsigned tile = draft ? blockIdx.x + gridDim.x * threadIdx.x
                              : blockIdx.x * 2 + threadIdx.x;
        if (tile < 128 && (draft || threadIdx.x < 2)) {
            const char *p = out + (draft ? 4 << 20 : 0) + tile * 8192;
            unsigned long long policy;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
            asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                         :
                         : "l"(p), "r"(8192), "l"(policy));
        }
    }

    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int head = warp % 48, row = warp / 48;
    if constexpr (Staged)
        cudaGridDependencySynchronize();
    // The cached first draft QKV is already BF16. The next four
    // projections return FP16 and must round to BF16 before RMSNorm.
    auto raw = input[warp * 32 + lane];
    Out x;
    if constexpr (std::is_same_v<In, Out>) {
        x = raw;
    } else {
        static_assert(draft && std::is_same_v<In, Four>);
        x = {__float22bfloat162_rn(widen(raw.lo)), __float22bfloat162_rn(widen(raw.hi))};
    }
    int slot = int(pos[row]);
    if (head >= 40) {
        v[(slot * 8 + head - 40) * 32 + lane] = x;
        return;
    }
    Out scale = (head < 32 ? qs : ks)[lane];
    Out c = cosine[row * 32 + lane], s = sine[row * 32 + lane];
    float2 a = widen(x.lo), b = widen(x.hi);
    // Preserve the reduction order in forktree/kernels.py::_epilogue.
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(a.x * a.x, a.y * a.y), b.x * b.x), b.y * b.y);
#pragma unroll
    for (int d = 16; d; d /= 2)
        sum += __shfl_xor_sync(~0u, sum, d);
    float inv = rsqrtf(__fadd_rn(sum * (1.f / 128), 1.e-6f));
    Out y = {rotate(normalized(x.lo, inv, scale.lo), c.lo, s.lo, lane),
             rotate(normalized(x.hi, inv, scale.hi), c.hi, s.hi, lane)};
    if (head < 32)
        q[(row * 32 + head) * 32 + lane] = y;
    else
        k[(slot * 8 + head - 32) * 32 + lane] = y;
}
} // namespace verifier

extern "C" int rotate_qk(cudaStream_t s, const verifier::Four *x, const verifier::Four *qs,
                         const verifier::Four *ks, const verifier::Four *cosine,
                         const verifier::Four *sine, const int64_t *pos, verifier::Four *q,
                         verifier::Four *k, verifier::Four *v) {
    verifier::rotary<false><<<96, 512, 0, s>>>(x, qs, ks, cosine, sine, pos, q, k, v, nullptr);
    return cudaGetLastError();
}

extern "C" int preview_output(cudaStream_t s, const verifier::Four *x, const verifier::Four *qs,
                              const verifier::Four *ks, const verifier::Four *cosine,
                              const verifier::Four *sine, const int64_t *pos, verifier::Four *q,
                              verifier::Four *k, verifier::Four *v, const char *out) {
    verifier::rotary<true><<<96, 512, 0, s>>>(x, qs, ks, cosine, sine, pos, q, k, v, out);
    return cudaGetLastError();
}

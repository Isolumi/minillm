// 32 verifier rows, each with 32 query, 8 key and 8 value heads.
// A warp handles a complete 128-element head. Two lanes 16 apart
// hold the two halves that RoPE pairs. Values bypass normalization.
namespace verifier {
struct alignas(8) Four {
    half2 lo, hi;
};

__device__ __forceinline__ half2 normalized(half2 a, float inverse, half2 scale) {
    float2 f = __half22float2(a);
    return __hmul2_rn(__floats2half2_rn(f.x * inverse, f.y * inverse), scale);
}

__device__ __forceinline__ half2 rotate(half2 x, half2 cosine, half2 sine, int lane) {
    half2 peer = __shfl_xor_sync(~0u, x, 16);
    if (lane < 16)
        peer = __hneg2(peer);
    // Keep the two half products rounded separately, as in the Triton kernel.
    return __hadd2_rn(__hmul2_rn(x, cosine), __hmul2_rn(peer, sine));
}

__global__ void rotary(const Four *input, const Four *qs, const Four *ks, const Four *cosine,
                       const Four *sine, const int64_t *pos, Four *q, Four *k, Four *v) {
    int warp = blockIdx.x * 16 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int head = warp % 48, row = warp / 48;
    Four x = input[warp * 32 + lane];
    int slot = int(pos[row]);
    if (head >= 40) {
        v[(slot * 8 + head - 40) * 32 + lane] = x;
        return;
    }
    Four scale = (head < 32 ? qs : ks)[lane];
    Four c = cosine[row * 32 + lane], s = sine[row * 32 + lane];
    float2 a = __half22float2(x.lo), b = __half22float2(x.hi);
    // Preserve the reduction order in forktree/kernels.py::_epilogue.
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(a.x * a.x, a.y * a.y), b.x * b.x), b.y * b.y);
#pragma unroll
    for (int d = 16; d; d /= 2)
        sum += __shfl_xor_sync(~0u, sum, d);
    float inv = rsqrtf(__fadd_rn(sum * (1.f / 128), 1.e-6f));
    Four y = {rotate(normalized(x.lo, inv, scale.lo), c.lo, s.lo, lane),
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
    verifier::rotary<<<96, 512, 0, s>>>(x, qs, ks, cosine, sine, pos, q, k, v);
    return cudaGetLastError();
}

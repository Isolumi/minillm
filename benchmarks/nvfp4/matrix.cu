// SM120a. A warp streams 16x64 tiles, reading the weight matrix once per
// projection. Each lane consumes a uint4 of E2M1 pairs in MMA register order.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

template <class T> struct alignas(16) Block {
    T values[16];
};

// One scaling factor for 16 consecutive values. We can afford a search over
// nearby E4M3 factors once at load time. MLP activations can try two factors.
template <bool Search, bool Refine = false, class T>
__device__ __forceinline__ void encode(Block<T> x, unsigned *bits, uint8_t *scales, int row,
                                       int group, int k, float inverse) {
    float a[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        a[j] = float(x.values[j]);
        peak = fmaxf(peak, fabsf(a[j]));
    }
    __nv_fp8_e4m3 factor(fmaxf(peak * (inverse * (1.f / 6)), 1.f / 512));
    if constexpr (Search) {
        float best = CUDART_INF_F;
        int start = factor.__x;
#pragma unroll 1
        for (int delta = -4; delta <= 7; delta++) {
            __nv_fp8_e4m3 candidate;
            candidate.__x = min(max(1, start + delta), 126);
            float scale = float(candidate) / inverse;
            float error = 0, inv = 1.f / scale;
#pragma unroll
            for (float v : a) {
                float diff = v - float(__nv_fp4_e2m1(v * inv)) * scale;
                error += diff * diff;
            }
            if (error < best) {
                best = error;
                factor = candidate;
            }
        }
    }

    // For the calibrated MLP try mapping the peak to 4 as well as 6,
    // keeping the less lossy representation for this group of 16.
    if constexpr (Refine) {
        __nv_fp8_e4m3 alt(fmaxf(peak * (inverse * 0.25f), 1.f / 512));
        float u = inverse / float(factor), v = inverse / float(alt);
        float s = 1.f / u, t = 1.f / v;
        float err6 = 0, err4 = 0;
#pragma unroll
        for (float x : a) {
            float d6 = float(__nv_fp4_e2m1(x * u)) * s - x;
            float d4 = float(__nv_fp4_e2m1(x * v)) * t - x;
            err6 += d6 * d6;
            err4 += d4 * d4;
        }
        if (err4 < err6)
            factor = alt;
    }
    // Within a tile: [row % 8, lane in group, K half, row / 8].
    // A lane holds rows g and g+8 at both offsets 0 and 32 along K.
    int tile = (row / 16) * (k / 64) + group / 4;
    int high = (row % 16) / 8;
    int base = tile * 128 + (row % 8) * 16 + (group % 2) * 8 + high + ((group % 4) / 2) * 2;
    scales[tile * 64 + (row % 8) * 8 + high * 4 + group % 4] = factor.__x;
    float multiplier = inverse / float(factor);
#pragma unroll
    for (int j = 0; j < 2; j++) {
        unsigned packed = 0;
#pragma unroll
        for (int halfword = 0; halfword < 2; halfword++) {
            int i = j * 8 + halfword * 4;
            auto v = make_float4(a[i] * multiplier, a[i + 1] * multiplier, a[i + 2] * multiplier,
                                 a[i + 3] * multiplier);
            packed |= unsigned(__nv_fp4x4_e2m1(v).__x) << (16 * halfword);
        }
        bits[base + 4 * j] = packed;
    }
}

template <bool Search, class T>
__global__ void pack(const Block<T> *x, unsigned *bits, uint8_t *scales, int k, int count,
                     float inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        encode<Search>(x[i], bits, scales, i / (k / 16), i % (k / 16), k, inv);
}

__device__ float warp_sum(float x) {
#pragma unroll
    for (int j = 16; j; j >>= 1)
        x += __shfl_xor_sync(~0u, x, j);
    return x;
}

template <bool Add, class T, bool Refine = false>
__global__ void normalize(const Block<T> *x, const Block<T> *residual, const Block<T> *weight,
                          Block<T> *sum, unsigned *bits, uint8_t *scales, float inv) {
    int row = blockIdx.x, c = threadIdx.x, idx = row * 256 + c;
    Block<T> a = x[idx], w = weight[c], b;
    if constexpr (Add)
        b = residual[idx];
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        if constexpr (Add)
            a.values[j] = __hadd(a.values[j], b.values[j]);
        float v = float(a.values[j]);
        ss += v * v;
    }
    if constexpr (Add)
        sum[idx] = a;
    __shared__ float partial[8];
    ss = warp_sum(ss);
    if (c % 32 == 0)
        partial[c / 32] = ss;
    __syncthreads();
    ss = warp_sum(c % 32 < 8 ? partial[c % 32] : 0.f);
    float rms = rsqrtf(ss * (1.f / 4096.f) + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 16; j++)
        a.values[j] = __hmul(T(float(a.values[j]) * rms), w.values[j]);
    encode<false, Refine>(a, bits, scales, row, c, 4096, inv);
}

template <bool Refine>
__global__ void silu_mul(const Block<half> *x, unsigned *bits, uint8_t *scales, float inv) {
    constexpr int groups = 12288 / 16;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / groups, c = i % groups;
    auto a = x[2 * groups * row + c];
    auto b = x[2 * groups * row + c + groups];
#pragma unroll
    for (int j = 0; j < 16; j++) {
        float v = float(a.values[j]);
        a.values[j] = __hmul(half(v / (1.f + __expf(-v))), b.values[j]);
    }
    encode<false, Refine>(a, bits, scales, row, c, 12288, inv);
}

extern "C" int quantize(cudaStream_t stream, const void *x, unsigned *bits, uint8_t *scales, int m,
                        int k, float inv, int mode) {
    int count = m * (k / 16);
    int blocks = (count + 127) / 128;
    if (m <= 0 || k <= 0 || k % 64 || !(inv > 0))
        return -1;
    auto fp = static_cast<const Block<half> *>(x);
    if (mode == 2)
        pack<true><<<blocks, 128, 0, stream>>>(fp, bits, scales, k, count, inv);
    else if (mode == 1)
        pack<false><<<blocks, 128, 0, stream>>>(static_cast<const Block<__nv_bfloat16> *>(x), bits,
                                                scales, k, count, inv);
    else if (mode == 0)
        pack<false><<<blocks, 128, 0, stream>>>(fp, bits, scales, k, count, inv);
    else
        return -1;
    return cudaGetLastError();
}

extern "C" int rms(cudaStream_t stream, const void *x, const void *r, const void *w, void *sum,
                   unsigned *bits, uint8_t *scales, int m, float inv, int bf, int adaptive) {
    using FP = Block<half>;
    using BF = Block<__nv_bfloat16>;
    if ((bf && r) || (adaptive && !r))
        return -1;
    if (bf)
        normalize<false, __nv_bfloat16><<<m, 256, 0, stream>>>(
            (const BF *)x, nullptr, (const BF *)w, nullptr, bits, scales, inv);
    else if (adaptive)
        normalize<true, half, true><<<m, 256, 0, stream>>>(
            (const FP *)x, (const FP *)r, (const FP *)w, (FP *)sum, bits, scales, inv);
    else if (r)
        normalize<true><<<m, 256, 0, stream>>>((const FP *)x, (const FP *)r, (const FP *)w,
                                               (FP *)sum, bits, scales, inv);
    else
        normalize<false, half><<<m, 256, 0, stream>>>((const FP *)x, nullptr, (const FP *)w,
                                                      nullptr, bits, scales, inv);
    return cudaGetLastError();
}

extern "C" int gate(cudaStream_t stream, const Block<half> *x, unsigned *bits, uint8_t *scales,
                    int m, float inv, int adaptive) {
    if (adaptive)
        silu_mul<true><<<m * 6, 128, 0, stream>>>(x, bits, scales, inv);
    else
        silu_mul<false><<<m * 6, 128, 0, stream>>>(x, bits, scales, inv);
    return cudaGetLastError();
}

__device__ __forceinline__ void mma(float4 &d, uint4 a, unsigned b0, unsigned b1, unsigned l,
                                    unsigned r) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32."
                 "e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(l), "r"(r));
}

// The activation tiles are reused by every output tile, while a weight
// tile has just one consumer. Hint L1 to evict weights before activations.
__device__ __forceinline__ uint4 keep(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
// The weight stream is much larger than L2. Give reused keys, values
// and scratch a chance to stay in L2 when streaming a projection.
__device__ __forceinline__ unsigned long long stream_policy() {
    unsigned long long policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

template <bool Stream> __device__ __forceinline__ uint4 once(const uint4 *p) {
    uint4 v;
    if constexpr (Stream) {
        asm volatile("ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(stream_policy()));
    } else {
        asm volatile("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}
template <bool Stream> __device__ __forceinline__ uint2 read_scales(const uint2 *p) {
    if constexpr (!Stream)
        return *p;
    uint2 v;
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v2.u32 {%0,%1},[%2],%3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(stream_policy()));
    return v;
}
// One CTA computes M rows by N columns, splitting K across Warps.
// A 16-column weight tile provides two 8-column B fragments.
template <int M, int N, int Warps, int Unroll, bool Stream>
__global__ void product(const uint4 *__restrict__ x, const unsigned *__restrict__ sx,
                        const uint4 *__restrict__ w, const unsigned *__restrict__ sw, half *y,
                        int n, int k, float alpha) {
    constexpr int A = M / 16, B = N / 16;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int base = blockIdx.x * B;
    int group = lane / 4, sub = lane % 4;
    int tiles = k / 64;
    float4 acc[A][B][2] = {};
#pragma unroll Unroll
    for (int z = warp; z < tiles; z += Warps) {
        uint4 av[A], bv[B];
        unsigned al[A];
        uint2 bs[B];
#pragma unroll
        for (int j = 0; j < B; j++) {
            int pos = (base + j) * tiles + z;
            bv[j] = once<Stream>(w + pos * 32 + lane);
            bs[j] = read_scales<Stream>(reinterpret_cast<const uint2 *>(sw + pos * 16 + 2 * group));
        }
#pragma unroll
        for (int i = 0; i < A; i++) {
            int pos = i * tiles + z;
            av[i] = keep(x + pos * 32 + lane);
            al[i] = sx[pos * 16 + 2 * group + (sub % 2)];
        }
#pragma unroll
        for (int i = 0; i < A; i++) {
#pragma unroll
            for (int j = 0; j < B; j++) {
                auto h = bv[j];
                auto sc = bs[j];
                mma(acc[i][j][0], av[i], h.x, h.z, al[i], sc.x);
                mma(acc[i][j][1], av[i], h.y, h.w, al[i], sc.y);
            }
        }
    }
    // The different K slices reduce in shared memory. One warp writes the result.
    __shared__ float4 partial[Warps - 1][A][B][2][32];
    {
        if (warp) {
#pragma unroll
            for (int i = 0; i < A; i++)
#pragma unroll
                for (int j = 0; j < B; j++)
#pragma unroll
                    for (int r = 0; r < 2; r++)
                        partial[warp - 1][i][j][r][lane] = acc[i][j][r];
        }
        __syncthreads();
        if (warp)
            return;
    }
#pragma unroll
    for (int i = 0; i < A; i++) {
#pragma unroll
        for (int j = 0; j < B; j++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                auto v = acc[i][j][r];
#pragma unroll
                for (int iwarp = 0; iwarp < Warps - 1; iwarp++) {
                    auto b = partial[iwarp][i][j][r][lane];
                    v.x += b.x;
                    v.y += b.y;
                    v.z += b.z;
                    v.w += b.w;
                }
                auto dest = y + (i * 16 + group) * n + (base + j) * 16 + r * 8 + 2 * sub;
                *reinterpret_cast<half2 *>(dest) = __floats2half2_rn(v.x * alpha, v.y * alpha);
                *reinterpret_cast<half2 *>(dest + 8 * n) =
                    __floats2half2_rn(v.z * alpha, v.w * alpha);
            }
        }
    }
}
// Fixed plans from the 5090 sweep. The fifteenth draft row is followed by
// one zero-padded row so both model shapes are multiples of sixteen.
template <bool Stream>
int dispatch(cudaStream_t stream, const uint4 *x, const unsigned *sx, const uint4 *w,
             const unsigned *sw, half *y, int m, int n, int k, float alpha) {
    if (alpha > 0 && m == 32 && n == 151936 && (k == 2560 || k == 1536)) {
        product<32, 16, 8, 1, Stream><<<n / 16, 256, 0, stream>>>(x, sx, w, sw, y, n, k, alpha);
        return cudaGetLastError();
    }
    if (!(alpha > 0) || (m != 16 && m != 32) ||
        (k != 4096 && !(n == 4096 && (k == 12288 || (m == 32 && k == 20480)))))
        return -1;
#define RUN(M, N, WARPS, UNROLL)                                                                   \
    product<M, N, WARPS, UNROLL, Stream>                                                           \
        <<<n / N, 32 * WARPS, 0, stream>>>(x, sx, w, sw, y, n, k, alpha)
    if (m == 32) {
        if (n == 24576)
            RUN(32, 16, 2, 1);
        else if (n == 4096 && k == 4096)
            RUN(32, 32, 8, 2);
        else if (n == 6144)
            RUN(32, 16, 8, 2);
        else if (n == 10240)
            RUN(32, 16, 4, 1);
        else if (n == 4096 || n == 151936)
            RUN(32, 16, 8, 1);
        else
            return -1;
    } else {
        if (n == 24576)
            RUN(16, 16, 4, 1);
        else if (n == 98304)
            RUN(16, 16, 2, 2);
        else if (n == 4096 && k == 12288)
            RUN(16, 16, 8, 2);
        else if (n == 6144 || n == 4096)
            RUN(16, 16, 8, 1);
        else
            return -1;
    }
#undef RUN
    return cudaGetLastError();
}

extern "C" int project(cudaStream_t stream, const uint4 *x, const unsigned *sx, const uint4 *w,
                       const unsigned *sw, half *y, int m, int n, int k, float alpha) {
    return dispatch<false>(stream, x, sx, w, sw, y, m, n, k, alpha);
}
extern "C" int stream_project(cudaStream_t stream, const uint4 *x, const unsigned *sx,
                              const uint4 *w, const unsigned *sw, half *y, int m, int n, int k,
                              float alpha) {
    return dispatch<true>(stream, x, sx, w, sw, y, m, n, k, alpha);
}

#include "verify.cuh"

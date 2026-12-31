// SM120a. A warp streams 16x64 tiles, reading the weight matrix once per
// projection. Each lane consumes a uint4 of E2M1 pairs in MMA register order.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <type_traits>

template <class T> struct alignas(16) Block {
    T values[16];
};

// One scaling factor for 16 consecutive values. We can afford a search over
// nearby E4M3 factors once at load time. MLP activations can try two factors.
template <bool Search, bool Refine = false, bool Native = false, class T>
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

    // Compare the same two E4M3 scales for every calibrated MLP block.
    // Pack pairs as we measure their reconstruction error. The chosen bits
    // are already available, so there is no third conversion on this path.
    unsigned chosen[2] = {};
    if constexpr (Refine) {
        __nv_fp8_e4m3 alt(fmaxf(peak * (inverse * 0.25f), 1.f / 512));
        float u = inverse / float(factor), v = inverse / float(alt);
        float s = 1.f / u, t = 1.f / v;
        float err6 = 0, err4 = 0;
        unsigned other[2] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float x0 = a[2 * j], x1 = a[2 * j + 1];
            auto e = __nv_fp4x2_e2m1(make_float2(x0 * u, x1 * u));
            auto f = __nv_fp4x2_e2m1(make_float2(x0 * v, x1 * v));
            int shift = 8 * (j % 4);
            chosen[j / 4] |= unsigned(e.__x) << shift;
            other[j / 4] |= unsigned(f.__x) << shift;
            auto c = static_cast<float2>(e), d = static_cast<float2>(f);
            float dx = c.x * s - x0, dy = c.y * s - x1;
            float dz = d.x * t - x0, dw = d.y * t - x1;
            err6 += dx * dx;
            err6 += dy * dy;
            err4 += dz * dz;
            err4 += dw * dw;
        }
        if (err4 < err6) {
            factor = alt;
            chosen[0] = other[0];
            chosen[1] = other[1];
        }
    }
    int base;
    constexpr int stride = Native ? 1 : 4;
    if constexpr (Native) {
        // scaled_mm consumes adjacent E2M1 pairs and a 32x4x4 scale swizzle.
        base = row * (k / 8) + 2 * group;
        int tile = (row / 128) * (k / 64) + group / 4;
        int slot = (tile * 32 + row % 32) * 16 + (row / 32) % 4 * 4 + group % 4;
        scales[slot] = factor.__x;
    } else {
        // Within a tile: [row % 8, lane in group, K half, row / 8].
        // A lane holds rows g and g+8 at both offsets 0 and 32 along K.
        int tile = (row / 16) * (k / 64) + group / 4;
        int high = (row % 16) / 8;
        base = tile * 128 + (row % 8) * 16 + (group % 2) * 8 + high + ((group % 4) / 2) * 2;
        scales[tile * 64 + (row % 8) * 8 + high * 4 + group % 4] = factor.__x;
    }
    if constexpr (Refine) {
        bits[base] = chosen[0];
        bits[base + stride] = chosen[1];
        return;
    }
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
        bits[base + stride * j] = packed;
    }
}

template <bool Search, bool Native = false, class T>
__global__ void pack(const Block<T> *x, unsigned *bits, uint8_t *scales, int k, int count,
                     float inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        encode<Search, false, Native>(x[i], bits, scales, i / (k / 16), i % (k / 16), k, inv);
}

__device__ float warp_sum(float x) {
#pragma unroll
    for (int j = 16; j; j >>= 1)
        x += __shfl_xor_sync(~0u, x, j);
    return x;
}

// Preview the first K tiles of the gate and up projections during their
// input normalization. There are 32 row blocks and two 24 MiB weight planes.
// This only changes when cache lines are requested. The product still loads
// the original weights and works even if the hardware ignores the hint.
__device__ __forceinline__ void prefetch_gate(const char *data) {
    constexpr int bytes = 16384;
    constexpr int stride = 32768;
    constexpr int offset = 12288 * 4096 / 2;
    if (threadIdx.x < 4) {
        int column = blockIdx.x + threadIdx.x * 32;
        const char *p = data + column * stride;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" : : "l"(p), "r"(bytes));
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :
                     : "l"(p + offset), "r"(bytes));
    }
}

// A staged MLP reads the first stripes of gate and up together. Cover 8 MiB
// with 32 blocks. The packed three-bit tiles prefer smaller chunks per lane.
template <int Bytes>
__device__ __forceinline__ void prefetch_stripes(const char *data) {
    static_assert(Bytes == 32768 || Bytes == 65536);
    if (threadIdx.x < 262144 / Bytes) {
        int chunk = threadIdx.x * 32 + blockIdx.x;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :
                     : "l"(data + chunk * Bytes), "r"(Bytes));
    }
}

// The weight stream is much larger than L2. Give reused keys, values
// and scratch a chance to stay in L2 when streaming a projection.
__device__ __forceinline__ unsigned long long stream_policy() {
    unsigned long long policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

// A compact 6144 x 4096 QKV matrix has 1152 KiB of scales. Each of
// the 32 blocks requests four 9 KiB pieces. This also fits in the
// uncompressed scale buffer. Reads after the hint are ordinary loads.
__device__ __forceinline__ void prefetch_qkv(const char *scales) {
    if (threadIdx.x < 4) {
        constexpr int bytes = 9216;
        int tile = threadIdx.x * 32 + blockIdx.x;
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                     :
                     : "l"(scales + bytes * tile), "r"(bytes), "l"(stream_policy()));
    }
}

enum class Prefetch { None, Gate, QKV, PairedGate, StripedGate };

template <bool Add, class T, bool Refine = false, bool Native = false,
          Prefetch Next = Prefetch::None, bool Staged = false>
__global__ void normalize(const Block<T> *x, const Block<half> *residual, const Block<T> *weight,
                          Block<T> *sum, unsigned *bits, uint8_t *scales, float inv,
                          const char *weights = nullptr) {
    if constexpr (Next == Prefetch::QKV)
        prefetch_qkv(weights);
    else if constexpr (Next == Prefetch::Gate)
        prefetch_gate(weights);
    else if constexpr (Next == Prefetch::PairedGate)
        prefetch_stripes<32768>(weights);
    else if constexpr (Next == Prefetch::StripedGate)
        prefetch_stripes<65536>(weights);
    int row = blockIdx.x, c = threadIdx.x, idx = row * 256 + c;
    // A draft QKV reads the preceding bridge output directly. With
    // a residual, only that residual comes from the preceding product.
    if constexpr (Staged && !Add)
        cudaGridDependencySynchronize();
    Block<T> a = x[idx], w = weight[c];
    if constexpr (Staged && Add)
        cudaGridDependencySynchronize();
    if constexpr (Staged)
        cudaTriggerProgrammaticLaunchCompletion();
    Block<half> b;
    if constexpr (Add)
        b = residual[idx];
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        if constexpr (Add) {
            // The output projection returns FP16. Round before adding it
            // to the BF16 draft stream, as in the separate operations.
            a.values[j] = __hadd(a.values[j], T(float(b.values[j])));
        }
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
    encode<false, Refine, Native>(a, bits, scales, row, c, 4096, inv);
}

template <bool Refine, bool Native = false>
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
    encode<false, Refine, Native>(a, bits, scales, row, c, 12288, inv);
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
    if (adaptive && (bf || !r))
        return -1;
    if (bf && r)
        normalize<true, __nv_bfloat16><<<m, 256, 0, stream>>>(
            (const BF *)x, (const FP *)r, (const BF *)w, (BF *)sum, bits, scales, inv);
    else if (bf)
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

extern "C" int qkv_rms(cudaStream_t stream, const Block<half> *x, const Block<half> *r,
                       const Block<half> *w, Block<half> *sum, unsigned *bits, uint8_t *scales,
                       float inv, const char *factors) {
    if (!r || !factors || !(inv > 0))
        return -1;
    normalize<true, half, false, false, Prefetch::QKV>
        <<<32, 256, 0, stream>>>(x, r, w, sum, bits, scales, inv, factors);
    return cudaGetLastError();
}

extern "C" int gate_rms(cudaStream_t stream, const Block<half> *x, const Block<half> *r,
                        const Block<half> *w, Block<half> *sum, unsigned *bits, uint8_t *scales,
                        float inv, const char *weights) {
    if (!r || !weights || !(inv > 0))
        return -1;
    normalize<true, half, true, false, Prefetch::Gate>
        <<<32, 256, 0, stream>>>(x, r, w, sum, bits, scales, inv, weights);
    return cudaGetLastError();
}

// Same weight layout and hint as the target. Keep the draft's BF16
// residual and its unrefined scale rule during the normalization.
extern "C" int draft_gate_rms(cudaStream_t stream, const Block<__nv_bfloat16> *x,
                              const Block<half> *r, const Block<__nv_bfloat16> *w,
                              Block<__nv_bfloat16> *sum, unsigned *bits, uint8_t *scales,
                              float inv, const char *weights) {
    if (!r || !weights || !(inv > 0))
        return -1;
    normalize<true, __nv_bfloat16, false, false, Prefetch::Gate>
        <<<32, 256, 0, stream>>>(x, r, w, sum, bits, scales, inv, weights);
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

#include "scale_bits.cuh"

struct StripedDown {
    const unsigned *data;
};

// Formats that pack two 16-column tiles together supply their own
// weight/scale loader. The accumulation and reduction stay identical.
struct PairedTiles {};
// Also start the first down-projection weight load before its input is ready.
struct PreloadedPair : PairedTiles {};

// One CTA computes M rows by N columns, splitting K across Warps.
// A 16-column weight tile provides two 8-column B fragments.
// The preceding grid writes x and sx. Avoid read-only restrict loads of
// those buffers across the programmatic dependency.
template <int M, int N, int Warps, int Unroll, bool Stream, bool Pair, bool Staged = false,
          class Scales>
__device__ __forceinline__ void
accumulate(const uint4 *x, const unsigned *sx, const uint4 *__restrict__ w, Scales sw, int k,
           float4 (&acc)[M / 16][N / 16][2]) {
    constexpr int A = M / 16, B = N / 16;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int group = lane / 4, sub = lane % 4;
    int tiles = k / 64;
    auto fetch = [&](int z, uint4 (&bv)[B], uint2 (&bs)[B]) {
        if constexpr (std::is_base_of_v<PairedTiles, Scales>) {
            static_assert(B == 2);
            sw.template fetch<Pair>(w, tiles, z, lane, bv, bs);
        } else if constexpr (std::is_same_v<Scales, StripedDown>) {
            // All 128 column blocks advance through K together. Store the
            // next 16 pairs of 16x64 tiles for each block in a single stripe.
            static_assert(B == 2 && !Pair);
            int pos = ((z / 16) * 128 + blockIdx.x) * 16 + z % 16;
#pragma unroll
            for (int j = 0; j < 2; j++)
                bv[j] = once<true>(w + (pos * 2 + j) * 32 + lane);
            PackedScales{sw.data}.read_pair<false>(bs, pos, group);
        } else {
#pragma unroll
            for (int j = 0; j < B; j++) {
                // Paired columns produce the gate and up values for the same
                // channels. The checkpoint stores these in two separate halves.
                int col = Pair ? blockIdx.x + j * (12288 / 16) : blockIdx.x * B + j;
                int pos = col * tiles + z;
                bv[j] = once<Stream>(w + pos * 32 + lane);
                if constexpr (std::is_pointer_v<Scales>) {
                    auto p = reinterpret_cast<const uint2 *>(sw + pos * 16 + 2 * group);
                    bs[j] = read_scales<Stream>(p);
                } else if constexpr (B == 1 || !std::is_same_v<Scales, PackedScales>) {
                    bs[j] = sw.read(pos, group);
                }
            }
            if constexpr (B == 2 && std::is_same_v<Scales, PackedScales>)
                sw.template read_pair<Pair>(bs, blockIdx.x * tiles + z, group);
        }
    };
    auto update = [&](int z, uint4 (&bv)[B], uint2 (&bs)[B]) {
        uint4 av[A];
        unsigned al[A];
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
    };
    // The 16-column QKV and the paired gate/up projections both follow
    // normalization. Read their first weight tile before the pack finishes.
    constexpr bool lead = Staged && (N == 16 || Pair || std::is_base_of_v<PreloadedPair, Scales>);
    if constexpr (Staged) {
        uint4 bv[B];
        uint2 bs[B];
        if constexpr (lead)
            fetch(warp, bv, bs);
        cudaGridDependencySynchronize();
        if constexpr (lead)
            update(warp, bv, bs);
    }
#pragma unroll Unroll
    for (int z = warp + (lead ? Warps : 0); z < tiles; z += Warps) {
        uint4 bv[B];
        uint2 bs[B];
        fetch(z, bv, bs);
        update(z, bv, bs);
    }
}

template <int M, int N, int Warps, int Unroll, bool Stream>
__global__ void product(const uint4 *__restrict__ x, const unsigned *__restrict__ sx,
                        const uint4 *__restrict__ w, const unsigned *__restrict__ sw, half *y,
                        int n, int k, float alpha) {
    constexpr int A = M / 16, B = N / 16;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int base = blockIdx.x * B;
    int group = lane / 4, sub = lane % 4;
    float4 acc[A][B][2] = {};
    accumulate<M, N, Warps, Unroll, Stream, false>(x, sx, w, sw, k, acc);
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
// Share the epilogue while preserving the original reduction order.
// Target products use eight warps. The draft KV projection uses four.
template <int N, int K, int Unroll, int M, bool Staged = false, int Warps = 8, class Scales>
__device__ __forceinline__ void
distributed_impl(const uint4 *x, const unsigned *sx, const uint4 *__restrict__ w, Scales sw,
                 half *y, int n, float alpha) {
    constexpr int B = N / 16;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    constexpr int A = M / 16, fragments = 2 * A * B;
    static_assert(M % 16 == 0 && fragments <= 2 * Warps);
    float4 acc[A][B][2] = {};
    accumulate<M, N, Warps, Unroll, true, false, Staged>(x, sx, w, sw, K, acc);
    if constexpr (Staged)
        cudaTriggerProgrammaticLaunchCompletion();
    __shared__ float4 partial[Warps][fragments][32];
#pragma unroll
    for (int f = 0; f < fragments; f++)
        partial[warp][f][lane] = acc[f / (2 * B)][(f / 2) % B][f % 2];
    __syncthreads();
    auto store = [&](int f, int slot) {
        int i = f / (2 * B), j = f / 2 % B, r = f % 2;
        auto a = partial[0][f][slot];
#pragma unroll
        for (int t = 1; t < Warps; t++) {
            auto b = partial[t][f][slot];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
        }
        auto dst = y + (i * 16 + slot / 4) * n + blockIdx.x * N + j * 16 + r * 8 + 2 * (slot % 4);
        *reinterpret_cast<half2 *>(dst) = __floats2half2_rn(a.x * alpha, a.y * alpha);
        *reinterpret_cast<half2 *>(dst + 8 * n) = __floats2half2_rn(a.z * alpha, a.w * alpha);
    };
    if constexpr (M <= 32 && !std::is_same_v<Scales, PackedScales> &&
                  !std::is_same_v<Scales, StripedDown>) {
        constexpr int chunks = fragments * 32 / Warps;
        if (lane < chunks) {
            int offset = warp * chunks + lane;
            store(offset / 32, offset % 32);
        }
    } else {
        // Give each warp whole fragments. Wider tiles can have up to
        // sixteen fragments per CTA, with two reductions per warp.
#pragma unroll
        for (int f = warp; f < fragments; f += Warps)
            store(f, lane);
    }
}

template <int N, int K, int Unroll, int M = 32>
__global__ void distributed(const uint4 *__restrict__ x, const unsigned *__restrict__ sx,
                            const uint4 *__restrict__ w, const unsigned *__restrict__ sw, half *y,
                            int n, float alpha) {
    distributed_impl<N, K, Unroll, M>(x, sx, w, sw, y, n, alpha);
}

// Replace the M x 24576 intermediate with M x 16 gate/up pairs per
// CTA. Each pair rounds to FP16 at the original GEMM boundary. Preserve
// the SiLU and multiplication rounding points before NVFP4 encoding.
template <int M, bool Refine = true, bool Staged = false, class Scales>
__device__ __forceinline__ void
fused_mlp_impl(const uint4 *x, const unsigned *sx, const uint4 *__restrict__ w, Scales sw,
               unsigned *bits, uint8_t *scales, float inv, float alpha) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int group = lane / 4, sub = lane % 4;
    static_assert(M >= 16 && M <= 64 && M % 16 == 0);
    constexpr int A = M / 16;
    float4 acc[A][2][2] = {};
    constexpr bool standard = M == 32 && !std::is_same_v<Scales, PackedScales>;
    constexpr int Unroll = standard ? 4 : 2;
    accumulate<M, 32, 2, Unroll, true, true, Staged>(x, sx, w, sw, 4096, acc);
    if constexpr (Staged)
        cudaTriggerProgrammaticLaunchCompletion();
    __shared__ float4 parts[2][A][2][2][32];
#pragma unroll
    for (int f = 0; f < 4 * A; f++) {
        int i = f / 4, j = f / 2 % 2, r = f % 2;
        parts[warp][i][j][r][lane] = acc[i][j][r];
    }
    __syncthreads();
    __shared__ __align__(16) half2 buf[M][8];
    auto combine = [&](float a, float b) {
        float v = float(half(a * alpha));
        return __hmul(half(v / (1.f + __expf(-v))), half(b * alpha));
    };
    // For the compact scales and wider tiles, each warp owns eight
    // channels of every row. This also balances odd tile counts.
#pragma unroll
    for (int fragment = 0; fragment < A; fragment++) {
        int tile = standard ? warp : fragment;
        int r = standard ? fragment : warp;
        auto reduce = [&](int j) {
            auto a = parts[0][tile][j][r][lane], b = parts[1][tile][j][r][lane];
            return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        };
        auto gate = reduce(0), up = reduce(1);
        int row = tile * 16 + group;
        buf[row][r * 4 + sub] = __halves2half2(combine(gate.x, up.x), combine(gate.y, up.y));
        buf[row + 8][r * 4 + sub] =
            __halves2half2(combine(gate.z, up.z), combine(gate.w, up.w));
    }
    __syncthreads();
    if (threadIdx.x < M) {
        auto a = *reinterpret_cast<Block<half> *>(buf[threadIdx.x]);
        encode<false, Refine>(a, bits, scales, threadIdx.x, blockIdx.x, 12288, inv);
    }
}

template <int M, bool Refine = true>
__global__ void fused_mlp(const uint4 *__restrict__ x, const unsigned *__restrict__ sx,
                          const uint4 *__restrict__ w, const unsigned *__restrict__ sw,
                          unsigned *bits, uint8_t *scales, float inv, float alpha) {
    fused_mlp_impl<M, Refine>(x, sx, w, sw, bits, scales, inv, alpha);
}

extern "C" int gate_up(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                       const unsigned *sw, unsigned *bits, uint8_t *scales, float inv,
                       float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    fused_mlp<32><<<12288 / 16, 64, 0, s>>>(x, sx, w, sw, bits, scales, inv, alpha);
    return cudaGetLastError();
}

extern "C" int draft_gate(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                           const unsigned *sw, unsigned *bits, uint8_t *scales, float inv,
                           float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    fused_mlp<32, false><<<12288 / 16, 64, 0, s>>>(x, sx, w, sw, bits, scales, inv, alpha);
    return cudaGetLastError();
}

// Fixed plans from the 5090 sweep. The fifteenth draft row is followed by
// one zero-padded row so both model shapes are multiples of sixteen.
template <bool Stream>
int dispatch(cudaStream_t stream, const uint4 *x, const unsigned *sx, const uint4 *w,
             const unsigned *sw, half *y, int m, int n, int k, float alpha) {
    if (alpha > 0 && m == 16 && n == 98304 && (k == 1024 || k == 1280 || k == 1536 || k == 2048)) {
        product<16, 16, 2, 2, Stream><<<n / 16, 64, 0, stream>>>(x, sx, w, sw, y, n, k, alpha);
        return cudaGetLastError();
    }
    if (alpha > 0 && m == 32 &&
        ((n == 151936 && (k == 2560 || k == 1536)) ||
         (n == 98304 && (k == 4096 || k == 1536)))) {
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

extern "C" int fast_project(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                            const unsigned *sw, half *y, int m, int n, int k, float alpha) {
    if (!(alpha > 0) || m != 32)
        return -1;
    if (n == 4096 && k == 4096)
        distributed<32, 4096, 2><<<n / 32, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if (n == 6144 && k == 4096)
        distributed<16, 4096, 4><<<n / 16, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if (n == 4096 && k == 12288)
        distributed<32, 12288, 2><<<n / 32, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else
        return -1;
    return cudaGetLastError();
}

// Same MMA and reduction order as fast_project and gate_up. Only
// the weights' scale loads and the work distribution change.
template <int N, int K, int Unroll>
__global__ void distributed_six(const uint4 *x, const unsigned *sx, const uint4 *w,
                                PackedScales sw, half *y, int n, float alpha) {
    distributed_impl<N, K, Unroll, 32>(x, sx, w, sw, y, n, alpha);
}
template <bool Refine>
__global__ void fused_mlp_six(const uint4 *x, const unsigned *sx, const uint4 *w, PackedScales sw,
                              unsigned *bits, uint8_t *scales, float inv, float alpha) {
    fused_mlp_impl<32, Refine>(x, sx, w, sw, bits, scales, inv, alpha);
}

extern "C" int six_project(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                           const unsigned *sw, half *y, int m, int n, int k, float alpha) {
    if (!(alpha > 0) || m != 32)
        return -1;
    PackedScales z{sw};
    if (n == 4096 && k == 4096)
        distributed_six<32, 4096, 8><<<n / 32, 256, 0, s>>>(x, sx, w, z, y, n, alpha);
    else if (n == 6144 && k == 4096)
        distributed_six<16, 4096, 4><<<n / 16, 256, 0, s>>>(x, sx, w, z, y, n, alpha);
    else if (n == 4096 && k == 12288)
        distributed_six<32, 12288, 8><<<n / 32, 256, 0, s>>>(x, sx, w, z, y, n, alpha);
    else
        return -1;
    return cudaGetLastError();
}

__global__ void distributed_down(const uint4 *x, const unsigned *sx, const uint4 *w,
                                 StripedDown sw, half *y, float alpha) {
    distributed_impl<32, 12288, 8, 32>(x, sx, w, sw, y, 4096, alpha);
}

extern "C" int stripe_down(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                           const unsigned *sw, half *y, int m, int n, int k, float alpha) {
    if (!(alpha > 0) || m != 32 || n != 4096 || k != 12288)
        return -1;
    distributed_down<<<128, 256, 0, s>>>(x, sx, w, StripedDown{sw}, y, alpha);
    return cudaGetLastError();
}

extern "C" int six_gate_up(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                           const unsigned *sw, unsigned *bits, uint8_t *scales, float inv,
                           float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    PackedScales z{sw};
    fused_mlp_six<true><<<12288 / 16, 64, 0, s>>>(x, sx, w, z, bits, scales, inv, alpha);
    return cudaGetLastError();
}

extern "C" int six_draft_gate(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                              const unsigned *sw, unsigned *bits, uint8_t *scales, float inv,
                              float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    PackedScales z{sw};
    fused_mlp_six<false><<<12288 / 16, 64, 0, s>>>(x, sx, w, z, bits, scales, inv, alpha);
    return cudaGetLastError();
}

#include "verify.cuh"
#include "rotary.cuh"

#include "staged.cuh"

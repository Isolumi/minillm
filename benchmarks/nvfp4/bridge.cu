// DSpine projection kernels for a fixed 32-slot draft. Each weight fragment is
// packed by lane before graph capture. All eight warps split the K dimension.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace bridge {
using BF2 = __nv_bfloat162;

__device__ __forceinline__ void mma(float4 &s, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(s.x), "+f"(s.y), "+f"(s.z), "+f"(s.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

constexpr int Warps = 8;

// Each block computes 16 rows by 8 columns of three projections. Load the
// predecessor's code for key and value so a single block can produce the
// entire gated message. Only the final bridge needs the unrounded query.
__global__ void send(const unsigned *__restrict__ code, const uint2 *__restrict__ weight,
                     const float *scale, const BF2 *bias, unsigned short *message, float2 *query) {
    const int group = blockIdx.x % 64, start = blockIdx.x / 64 * 16;
    const int lane = threadIdx.x % 32, t = lane % 4, warp = threadIdx.x / 32;
    const int row = start + lane / 4;
    float4 acc[3] = {};
    const float g = *scale;
#pragma unroll 2
    for (int j = warp; j < 32; j += Warps) {
        uint2 b[3];
#pragma unroll
        for (int k = 0; k < 3; k++)
            b[k] = weight[((group + 64 * k) * 32 + j) * 32 + lane];
        auto p = code + j * 8 + t;
        auto read = [&](int lo, int hi) {
            return make_uint4(p[lo * 256], p[hi * 256], p[lo * 256 + 4], p[hi * 256 + 4]);
        };
        auto own = read(row, row + 8);
        // The anchor has no predecessor. Wrap the unused load in bounds.
        auto prev = read((row + 31) % 32, row + 7);
        mma(acc[0], own, b[0]);
        mma(acc[1], prev, b[1]);
        mma(acc[2], prev, b[2]);
    }
    __shared__ float4 partial[Warps][3][32];
#pragma unroll
    for (int k = 0; k < 3; k++)
        partial[warp][k][lane] = acc[k];
    __syncthreads();

    if (warp >= 2)
        return;
    const int r = row + warp * 8, j = group * 4 + t;
    if (r == 0) {
        message[j] = 0;
        return;
    }
    float2 f[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        auto get = [&](int w) {
            auto z = partial[w][k][lane];
            return warp ? make_float2(z.z, z.w) : make_float2(z.x, z.y);
        };
        float2 z = get(0);
#pragma unroll
        for (int w = 1; w < Warps; w++) {
            float2 a = get(w);
            z.x += a.x;
            z.y += a.y;
        }
        f[k] = __bfloat1622float2(__floats2bfloat162_rn(g * z.x, g * z.y));
    }
    auto offset = __bfloat1622float2(bias[j]);
    float2 q = make_float2(f[0].x + offset.x, f[0].y + offset.y);
    if (query)
        query[(r - 1) * 256 + j] = q;
    auto gate = [](float u, float k, float v) { return v * (1.f / (1.f + __expf(-(u + k)))); };
    float2 z = make_float2(gate(q.x, f[1].x, f[2].x), gate(q.y, f[1].y, f[2].y));
    message[r * 256 + j] = __nv_cvt_float2_to_fp8x2(z, __NV_SATFINITE, __NV_E4M3);
}

// Project all 32 rows back into the residual stream. Apply the same BF16
// rounding before the addition as in the unfused message write.
__global__ void write(const unsigned *__restrict__ message, const uint2 *__restrict__ weight,
                      const float *rms, const float *scale, BF2 *__restrict__ state) {
    const int lane = threadIdx.x % 32, row = lane / 4, t = lane % 4, warp = threadIdx.x / 32;
    const int col = blockIdx.x * 2;
    float4 acc[4] = {};
    const float g = *scale;
#pragma unroll 1
    for (int j = warp; j < 16; j += Warps) {
        uint2 b[2];
#pragma unroll
        for (int i = 0; i < 2; i++)
            b[i] = weight[((col + i) * 16 + j) * 32 + lane];
#pragma unroll
        for (int a = 0; a < 2; a++) {
            auto p = message + (16 * a + row) * 128 + j * 8 + t;
            uint4 x = make_uint4(p[0], p[8 * 128], p[4], p[8 * 128 + 4]);
            mma(acc[a * 2], x, b[0]);
            mma(acc[a * 2 + 1], x, b[1]);
        }
    }
    __shared__ float4 partial[Warps][4][32];
#pragma unroll
    for (int f = 0; f < 4; f++)
        partial[warp][f][lane] = acc[f];
    __syncthreads();

    if (warp >= 4)
        return;
    float4 a = partial[0][warp][lane];
#pragma unroll
    for (int w = 1; w < Warps; w++) {
        auto z = partial[w][warp][lane];
        a.x += z.x;
        a.y += z.y;
        a.z += z.z;
        a.w += z.w;
    }
    auto add = [&](int r, float x, float y) {
        int i = r * 2048 + (col + warp % 2) * 4 + t;
        float amount = rms[r];
        float2 u = __bfloat1622float2(state[i]);
        float2 d = __bfloat1622float2(__floats2bfloat162_rn(x * g, y * g));
        state[i] = __floats2bfloat162_rn(u.x + amount * d.x, u.y + amount * d.y);
    };
    int r = (warp / 2) * 16 + row;
    add(r, a.x, a.y);
    add(r + 8, a.z, a.w);
}
} // namespace bridge

extern "C" int bridge_send(cudaStream_t stream, const unsigned *code, const uint2 *weight,
                           const float *scale, const bridge::BF2 *bias, unsigned short *message,
                           float2 *query) {
    if (!code || !weight || !scale || !bias || !message)
        return -1;
    bridge::send<<<128, 256, 0, stream>>>(code, weight, scale, bias, message, query);
    return cudaGetLastError();
}

extern "C" int bridge_write(cudaStream_t stream, const unsigned *message, const uint2 *weight,
                            const float *scale, const float *rms, bridge::BF2 *state) {
    if (!message || !weight || !scale || !rms || !state)
        return -1;
    bridge::write<<<256, 256, 0, stream>>>(message, weight, rms, scale, state);
    return cudaGetLastError();
}

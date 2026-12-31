#include <cstdint>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
// Solve one pre-ordered group of 16 input channels for all output rows.
// W has already received the error feedback from every previous group.
// R is upper triangular with R.T @ R = inverse(damped activation gram).
enum class Levels { Full, Narrow, Dual, Fixed };

template <int CAND, bool Table, Levels Mode = Levels::Full>
__device__ __forceinline__ void solve_group(float *w, const float *r, float *e, unsigned *out,
                                            uint8_t *scales, int n, int k, int start, int block,
                                            int offset, float inverse, uint4 table) {
    // In dual mode the two half-warps try the same 16 scales with
    // different magnitude tables. A single scale and table win per group.
    constexpr bool dual = Mode == Levels::Dual;
    static_assert(dual ? (CAND == 32 && !Table) : CAND == 16);
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / CAND;
    int id = threadIdx.x % CAND;
    if (row >= n)
        return;
    float a[16], err[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        float x = w[row * k + start + j];
        peak = fmaxf(peak, fabsf(x));
        a[j] = x;
    }
    constexpr float peak_code = Mode == Levels::Narrow ? 1.75f : 6.f;
    __nv_fp8_e4m3 s(fmaxf(peak * (inverse / peak_code), 1.f / 512));
    if constexpr (Table)
        s.__x = reinterpret_cast<const unsigned char *>(&table)[id];
    else
        s.__x = min(126, max(1, int(s.__x) + (id & 15) - 5));
    float scale = float(s) / inverse, inv = inverse / float(s), cost = 0;
    unsigned code[2] = {};
#pragma unroll
    for (int j = 0; j < 16; j++) {
        float x = a[j];
#pragma unroll
        for (int i = 0; i < j; i++)
            x -= err[i] * r[(start + i) * k + start + j];
        float scaled = x * inv;
        if constexpr (Mode == Levels::Narrow) {
            scaled = fminf(1.5f, fmaxf(-2.f, scaled));
        } else if constexpr (Mode == Levels::Fixed) {
            // The single table has E2M1 magnitudes 1, 4, 6, 7. Round the
            // seven exact midpoints towards the greater signed value.
            if (scaled < 0)
                scaled = scaled < -5.f ? -6.f : scaled < -3.f ? -4.f : scaled < -1.25f ? -2.f : -.5f;
            else
                scaled = scaled < 1.25f ? .5f : scaled < 3.f ? 2.f : scaled < 5.f ? 4.f : 6.f;
        } else if constexpr (dual) {
            float a = fabsf(scaled);
            float nearest = (id & 16) ? (a < 1.f ? .5f : a < 2.25f ? 1.5f : a < 4.5f ? 3.f : 6.f)
                                      : (a < 1.25f ? .5f : a < 3.f ? 2.f : a < 5.f ? 4.f : 6.f);
            scaled = copysignf(nearest, scaled);
        }
        __nv_fp4_e2m1 q(scaled);
        if constexpr (Mode == Levels::Narrow) {
            // The three-bit format needs just one representation of zero.
            if (q.__x == 8)
                q.__x = 0;
        }
        float d = (x - float(q) * scale) / r[(start + j) * k + start + j];
        err[j] = d;
        code[j / 8] |= unsigned(q.__x) << (4 * (j % 8));
        cost += d * d;
    }
    float best = cost;
#pragma unroll
    for (int j = CAND / 2; j > 0; j >>= 1)
        best = fminf(best, __shfl_xor_sync(0xffffffff, best, j, CAND));
    int slot = cost == best ? id : CAND;
#pragma unroll
    for (int j = CAND / 2; j > 0; j >>= 1)
        slot = min(slot, __shfl_xor_sync(0xffffffff, slot, j, CAND));
    if (id != slot)
        return;
#pragma unroll
    for (int j = 0; j < 16; j++)
        e[row * block + offset + j] = err[j];
    int group = start / 16, tile = (row / 16) * (k / 64) + group / 4;
    int high = row % 16 / 8;
    int base = tile * 128 + row % 8 * 16 + group % 2 * 8 + high + (group % 4 / 2) * 2;
    // The E4M3 scale is always positive. Its sign bit can name the table.
    scales[tile * 64 + row % 8 * 8 + high * 4 + group % 4] =
        s.__x | (dual && (id & 16) ? 128 : 0);
    out[base] = code[0];
    out[base + 4] = code[1];
}

template <int CAND>
__global__ void solve(float *w, const float *r, float *e, unsigned *out, uint8_t *scales, int n,
                      int k, int start, int block, int offset, float inverse) {
    solve_group<CAND, false>(w, r, e, out, scales, n, k, start, block, offset, inverse, {});
}
extern "C" int feedback(cudaStream_t stream, float *w, const float *r, float *e, unsigned *out,
                        uint8_t *scales, int n, int k, int start, int block, int offset,
                        float inv) {
    if (n <= 0 || k <= 0 || inv <= 0 || n % 8 || k % 64 || start % 16 || start < 0 || start >= k ||
        offset + 16 > block)
        return -1;
    solve<16><<<n / 8, 128, 0, stream>>>(w, r, e, out, scales, n, k, start, block, offset, inv);
    return cudaGetLastError();
}

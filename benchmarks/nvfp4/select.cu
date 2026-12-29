#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// One CTA per row segment. Keys encode decreasing logit, then increasing
// column. The smallest of 32 disjoint maxima is a guaranteed lower bound
// on the 32nd largest key. Rank only candidates clearing this threshold.
template <int Threads, int Values, int Stage>
__global__ void reduce32(const uint16_t *x, const int *ids, int n, int *result) {
    constexpr int N = Threads * Values;
    int tile = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int start = tile * N;
    __shared__ uint32_t high[32];
    __shared__ uint32_t vals[N];
    __shared__ int size;
    if (tid < 32)
        high[tid] = 0;
    if (tid == 0)
        size = 0;
    // A positive 16-bit order key ranks finite FP16 values. Stage one
    // breaks ties towards lower token IDs within the tile. Stage two
    // sees each tile in sorted order, so its ties use the same rule.
    uint32_t keys[Values], greatest = 0;
#pragma unroll
    for (int r = 0; r < Values; ++r) {
        int local = r * Threads + tid, j = start + local;
        unsigned key = 0;
        if (j < n) {
            int col = Stage ? ids[row * n + j] : j;
            unsigned b = x[row * 151936 + col];
            // normalize -0 for deterministic equal zeros
            if (b == 0x8000)
                b = 0;
            unsigned mag = (b & 0x8000) ? (b ^ 65535u) : b + 32768u;
            key = (mag << 16) | (65535u - local);
        }
        keys[r] = key;
        greatest = max(greatest, key);
    }
    __syncthreads();
    // Stagger the stripes. Stage two reads 32 sorted scores per tile,
    // so always assigning lane 31 the lowest score would admit too many.
    atomicMax(high + ((lane + warp) & 31), greatest);
    __syncthreads();
    unsigned cutoff = __reduce_min_sync(~0u, high[lane]);
    int count = 0;
#pragma unroll
    for (int r = 0; r < Values; ++r)
        count += keys[r] >= cutoff;
    int sum = count;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        int v = __shfl_up_sync(~0u, sum, step);
        if (lane >= step)
            sum += v;
    }
    int base = 0;
    if (lane == 31)
        base = atomicAdd(&size, sum);
    int out = __shfl_sync(~0u, base, 31) + sum - count;
#pragma unroll
    for (int r = 0; r < Values; ++r)
        if (keys[r] >= cutoff)
            vals[out++] = keys[r];
    __syncthreads();
    int total = size;
    for (int idx = tid; idx < total; idx += Threads) {
        uint32_t me = vals[idx];
        unsigned rank = 0;
#pragma unroll 8
        for (int j = 0; j < total; ++j)
            rank += (me < vals[j]);
        if (rank < 32) {
            int id = start + (65535 - (me & 65535));
            result[(row * gridDim.x + tile) * 32 + rank] = Stage ? ids[row * n + id] : id;
        }
    }
}

extern "C" int select32(cudaStream_t stream, const uint16_t *x, int *tmp, int *y) {
    constexpr int n = 151936, columns = 4096, tiles = (n + columns - 1) / columns;
    // The final tile has more than 32 entries. Every stripe sees a real key.
    static_assert(tiles == 38 && n % columns >= 32 && tiles * 32 <= 256 * 5);
    reduce32<512, 8, 0><<<dim3(tiles, 32), 512, 0, stream>>>(x, nullptr, n, tmp);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    reduce32<256, 5, 1><<<dim3(1, 32), 256, 0, stream>>>(x, tmp, tiles * 32, y);
    return cudaGetLastError();
}

// Reduce eight regions of the proposal vocabulary to 16 IDs each. The
// projected logits use FP16 storage, BF16 comparisons and stable index ties.
namespace shortlist {
constexpr int K = 16, THREADS = 256, REGION = 12288, ITEMS = REGION / THREADS;
constexpr int VOCAB = 98304, MASK = (1 << 14) - 1, CAP = THREADS;
static_assert(REGION * 8 == VOCAB && REGION < MASK && D == 31 && M == K * 8);

__device__ __forceinline__ int key(BF x, int j) {
    int bits = __bfloat16_as_ushort(x);
    bits = bits == 0x8000 ? 0 : bits;
    int order = bits & 0x8000 ? bits ^ 0xffff : bits + 0x8000;
    return (order << 14) | (MASK - j);
}

__global__ void pool_candidates(const half *logits, const Id *mapping, Id *ids) {
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    mapping += (blockIdx.x % 8) * REGION;
    ids += blockIdx.x * K;
    auto x = reinterpret_cast<const half2 *>(logits + blockIdx.x * REGION);
    __shared__ int high[K], total, live[CAP], scratch[K][THREADS / 32];
    if (tid < K)
        high[tid] = 0;
    if (tid == K)
        total = 0;
    int values[ITEMS], peak = 0;
#pragma unroll
    for (int i = 0; i < ITEMS / 2; i++) {
        int j = tid + THREADS * i;
        auto a = __float22bfloat162_rn(__half22float2(x[j]));
        values[2 * i] = key(a.x, 2 * j);
        values[2 * i + 1] = key(a.y, 2 * j + 1);
        peak = max(peak, max(values[2 * i], values[2 * i + 1]));
    }
    // The minimum of K disjoint partition maxima cannot exceed the K-th
    // best key. Filter at that bound, count each warp and reserve space.
    __syncthreads();
    atomicMax(high + ((tid + warp) % K), peak);
    __syncthreads();
    int bound = __reduce_min_sync(ALL, lane < K ? high[lane] : 0x7fffffff);
    int count = 0;
#pragma unroll
    for (int i = 0; i < ITEMS; i++)
        count += values[i] >= bound;
    int end = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        int prev = __shfl_up_sync(ALL, end, offset);
        if (lane >= offset)
            end += prev;
    }
    int first = lane == 31 ? atomicAdd(&total, end) : 0;
    int slot = __shfl_sync(ALL, first, 31) + end - count;
    if (slot + count <= CAP) {
#pragma unroll
        for (int i = 0; i < ITEMS; i++)
            if (values[i] >= bound)
                live[slot++] = values[i];
    }
    __syncthreads();
    if (total <= CAP) {
        // Each key carries its position, so the store order above cannot
        // change ranks, even if all 12,288 rounded scores are identical.
        if (tid < total) {
            int v = live[tid], rank = 0;
#pragma unroll 8
            for (int j = 0; j < total; j++)
                rank += live[j] > v;
            if (rank < K)
                ids[rank] = mapping[MASK - (v & MASK)];
        }
        return;
    }
    // A skewed partition can retain too many keys. Use all original
    // register values and one cross-warp reduction per output in this case.
#pragma unroll 1
    for (int r = 0; r < K; ++r) {
        int best = 0;
#pragma unroll
        for (int j = 0; j < ITEMS; j++)
            best = max(best, values[j]);
        best = __reduce_max_sync(ALL, best);
        if (!lane)
            scratch[r][warp] = best;
        __syncthreads();
        best = __reduce_max_sync(ALL, lane < THREADS / 32 ? scratch[r][lane] : 0);
        if (!tid)
            ids[r] = mapping[MASK - (best & MASK)];
#pragma unroll
        for (int j = 0; j < ITEMS; j++)
            if (values[j] == best)
                values[j] = 0;
    }
}
} // namespace shortlist

extern "C" int pool_ids(cudaStream_t stream, const half *logits, const Id *mapping, Id *ids) {
    shortlist::pool_candidates<<<D * 8, shortlist::THREADS, 0, stream>>>(logits, mapping, ids);
    return cudaGetLastError();
}

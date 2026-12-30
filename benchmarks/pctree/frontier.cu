// Search a parent-conditioned tree. Each entry of bias[d,p,c] is already
// available from a single batched matrix multiplication over all depths.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

using Id = int64_t;
using BF = __nv_bfloat16;
#ifndef PCTREE_SHORTLIST
#define PCTREE_SHORTLIST 768
#endif
#ifndef PCTREE_DEPTH
#define PCTREE_DEPTH 15
#endif
static_assert(PCTREE_DEPTH == 15 || PCTREE_DEPTH == 31);
constexpr int W = 32, D = PCTREE_DEPTH, M = PCTREE_SHORTLIST, R = M / W;
static_assert(M >= W && M % W == 0);
constexpr unsigned ALL = ~0u;

__device__ float minimum(float x) {
    // All costs are nonnegative.
    return __uint_as_float(__reduce_min_sync(ALL, __float_as_uint(x)));
}

__device__ void cheapest(float *row, float &value, int &index) {
    float local = CUDART_INF_F;
    int pos = threadIdx.x;
#pragma unroll
    for (int j = 0; j < R; j++) {
        int i = threadIdx.x + W * j;
        float v = row[i];
        if (v < local) {
            local = v;
            pos = i;
        }
    }
    value = minimum(local);
    index = __reduce_min_sync(ALL, local == value ? pos : M);
}

// One warp computes a common cost and the distance from the best child.
// Both depend on the proposed parent but not the path used to reach it.
template <bool Adjust, bool Hints>
__device__ __forceinline__ float price_row(const BF *base, const BF *bias, float (&logits)[R],
                                          float inv_temp, float transition, float mass_scale,
                                          float depth_cost, unsigned matches, float bonus) {
    float peak = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < R; j++) {
        int i = threadIdx.x % W + W * j;
        float edge = Adjust ? transition * float(bias[i]) : float(bias[i]);
        float value = float(base[i]) + edge;
        if constexpr (Hints) {
            static_assert(R <= 32);
            if (matches & (1u << j))
                value += bonus;
        }
        logits[j] = value * inv_temp;
        peak = fmaxf(peak, logits[j]);
    }
#pragma unroll
    for (int step = 16; step; step /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(ALL, peak, step));
    float mass = 0;
#pragma unroll
    for (int j = 0; j < R; j++) {
        logits[j] = peak - logits[j];
        mass += __expf(-logits[j]);
    }
#pragma unroll
    for (int step = 16; step; step /= 2)
        mass += __shfl_xor_sync(ALL, mass, step);
    float log_mass = fmaxf(0.f, __logf(mass));
    return Adjust ? depth_cost + mass_scale * log_mass : log_mass;
}

// The defaults give an edge cost of -log p(child | parent). Other
// nonnegative penalties can use the same prefix search and tie ordering.
template <bool Adjust = false, bool Hints = false>
__device__ __forceinline__ void expand(const BF *base, const BF *bias, float *row, float price,
                                       float inv_temp, float transition = 1.f,
                                       float mass_scale = 1.f, float gap_scale = 1.f,
                                       float depth_cost = 0.f, unsigned matches = 0,
                                       float bonus = 0.f) {
    float logits[R];
    price += price_row<Adjust, Hints>(base, bias, logits, inv_temp, transition, mass_scale,
                                      depth_cost, matches, bonus);
#pragma unroll
    for (int j = 0; j < R; j++)
        row[threadIdx.x + W * j] = price + (Adjust ? gap_scale * logits[j] : logits[j]);
}

// A child's path cost cannot be smaller than its parent's. Visit the cheapest
// remaining prefix, expanding at most k parents per depth and k children per
// parent. For k=31 neither cap binds before the verifier budget is full.
template <class Score>
__device__ __forceinline__ void grow_tree(const Id *root, const Id *ids, const BF *base,
                                          const BF *bias, Id *tree, int *parents, int k,
                                          Score score) {
    extern __shared__ float edges[];
    int lane = threadIdx.x;
    int depth = 0, rank = 0, parent = -1;
    unsigned mask = 1;
    float price = 0;
    // Lane s owns node s and tracks its cheapest unselected child.
    int my_depth = 0, my_rank = 0, my_parent = -1, child = 0, used = 0;
    unsigned my_mask = 1;
    float best = CUDART_INF_F;
#pragma unroll 1
    for (int s = 0; s < W - 1; s++) {
        unsigned previous = __ballot_sync(ALL, lane < s && my_depth == depth);
        if (depth < D && __popc(previous) < k) {
            float *row = edges + s * M;
            score(base + depth * M, bias + (depth * M + rank) * M, row, price, depth);
            float value;
            int index;
            cheapest(row, value, index);
            if (lane == s) {
                best = value;
                child = index;
            }
        }
        if (lane == s) {
            my_depth = depth;
            my_rank = rank;
            my_parent = parent;
            my_mask = mask;
        }
        price = minimum(best);
        int shallow = __reduce_min_sync(ALL, best == price ? my_depth : D + 1);
        parent = __ffs(__ballot_sync(ALL, best == price && my_depth == shallow)) - 1;
        rank = __shfl_sync(ALL, child, parent);
        depth = shallow + 1;
        mask = __shfl_sync(ALL, my_mask, parent) | (1u << (s + 1));
        float *row = edges + parent * M;
        __syncwarp();
        if (lane == (rank % W))
            row[rank] = CUDART_INF_F;
        float next;
        int index;
        cheapest(row, next, index);
        if (lane == parent) {
            best = ++used < k ? next : CUDART_INF_F;
            child = index;
        }
    }
    if (lane == W - 1) {
        my_depth = depth;
        my_rank = rank;
        my_parent = parent;
        my_mask = mask;
    }
    tree[lane] = lane ? ids[(my_depth - 1) * M + my_rank] : root[0];
    tree[W + lane] = my_depth;
    tree[2 * W + lane] = my_mask;
    parents[lane] = my_parent;
}

__global__ void build_tree(const Id *root, const Id *ids, const BF *base, const BF *bias,
                           Id *tree, int *parents, int k, float inv_temp) {
    auto cost = [=](const BF *v, const BF *b, float *row, float price, int) {
        expand(v, b, row, price, inv_temp);
    };
    grow_tree(root, ids, base, bias, tree, parents, k, cost);
}

constexpr int BYTES = (W - 1) * M * sizeof(float);
extern "C" int setup(int width, int depth, int shortlist) {
    if (width != W || depth != D || shortlist != M)
        return -1;
    return cudaFuncSetAttribute(build_tree, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES);
}
extern "C" int plan_tree(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                         const BF *bias, Id *tree, int *parents, int k, float temp) {
    if (k < 2 || k >= W || !(temp > 0))
        return -1;
    build_tree<<<1, W, BYTES, stream>>>(root, ids, base, bias, tree, parents, k, 1.f / temp);
    return cudaGetLastError();
}

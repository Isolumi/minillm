// Keep the original planner and its diagnostic extension in the same library.
#include "../pctree/diagnostics/extend.cu"
#include "prices.cuh"

static_assert(W == 32 && M == 128 && D == 31 && BYTES <= 48 * 1024);

// Index by the length committed by the *previous* verification. The first
// draft of a request sees zero. There is no extra host read or kernel launch.
__global__ void price_tree(const Id *root, const Id *ids, const BF *base, const BF *bias, Id *tree,
                           int *parents, const int *result, const float *terms) {
    grow_tree(root, ids, base, bias, tree, parents, W - 1, TreePrices{result, terms});
}

extern "C" int plan_priced(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                           const BF *bias, Id *tree, int *parents, const int *result,
                           const float *terms) {
    price_tree<<<1, W, BYTES, stream>>>(root, ids, base, bias, tree, parents, result, terms);
    return cudaGetLastError();
}

// Qwen scores the entire tree. Keep the parent token and the token it predicts
// for each real row, including rejected branches. A prompt copy can be padded
// with unused slots. Their parent indices are negative, as is the real root's.
__global__ void remember_pairs(int2 *pairs, const Id *tree, const int *parents, const Id *choices) {
    int i = threadIdx.x;
    pairs[i] = make_int2(i && parents[i] < 0 ? -1 : int(tree[i]), int(choices[i]));
}

extern "C" int save_pairs(cudaStream_t stream, int2 *pairs, const Id *tree, const int *parents,
                          const Id *choices) {
    remember_pairs<<<1, W, 0, stream>>>(pairs, tree, parents, choices);
    return cudaGetLastError();
}

struct Recycle {
    TreePrices prices;
    const Id *ids;
    const BF *edges;
    int root;
    int2 pair;
    float bonus;

    __device__ __forceinline__ void operator()(const BF *v, const BF *b, float *row, float price,
                                               int depth) const {
        // b points to edges[depth, parent_rank, :]. Each lane owns one
        // previous pair and four potential children of the current parent.
        int rank = (b - edges) / M - depth * M;
        int parent = depth ? int(ids[(depth - 1) * M + rank]) : root;
        int child[R];
#pragma unroll
        for (int j = 0; j < R; ++j)
            child[j] = int(ids[depth * M + j * W + threadIdx.x]);
        unsigned candidates = __ballot_sync(ALL, pair.x == parent);
        unsigned matches = 0;
        while (candidates) {
            int token = __shfl_sync(ALL, pair.y, __ffs(candidates) - 1);
#pragma unroll
            for (int j = 0; j < R; ++j)
                if (child[j] == token)
                    matches |= 1u << j;
            candidates &= candidates - 1;
        }
        // Apply the bonus once, even if several nodes predicted the same token.
        const float *p = prices.schedule(depth);
        expand<true, true>(v, b, row, price, p[0], p[1], p[2], p[3], p[4], matches, bonus);
    }
};

__global__ void recycle_tree(const Id *root, const Id *ids, const BF *base, const BF *bias,
                             Id *tree, int *parents, const int *result, const float *terms,
                             const int2 *pairs, float bonus) {
    // The first draft after reset must ignore all predictions from the previous request.
    int2 pair = result[0] ? pairs[threadIdx.x] : make_int2(-1, -1);
    Recycle cost{{result, terms}, ids, bias, int(root[0]), pair, bonus};
    grow_tree(root, ids, base, bias, tree, parents, W - 1, cost);
}

extern "C" int plan_recycled(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                             const BF *bias, Id *tree, int *parents, const int *result,
                             const float *terms, const int2 *pairs, float bonus) {
    recycle_tree<<<1, W, BYTES, stream>>>(root, ids, base, bias, tree, parents, result, terms,
                                          pairs, bonus);
    return cudaGetLastError();
}

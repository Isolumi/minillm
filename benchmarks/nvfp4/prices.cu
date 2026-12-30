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

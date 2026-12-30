// Keep the original planner and its diagnostic extension in the same library.
#include "../pctree/diagnostics/extend.cu"

static_assert(W == 32 && M == 128 && D == 31 && BYTES <= 48 * 1024);

// Index by the length committed by the *previous* verification. The first
// draft of a request sees zero. There is no extra host read or kernel launch.
__global__ void price_tree(const Id *root, const Id *ids, const BF *base, const BF *bias, Id *tree,
                           int *parents, const int *result, const float *terms) {
    int last = result[0];
    int policy = last == 0 ? 0 : (last <= 8 ? 1 : 2);
    auto cost = [=](const BF *v, const BF *b, float *row, float price, int depth) {
        int segment = depth == 0 ? 0 : (depth < 4 ? 1 : 2);
        const float *p = terms + (policy * 3 + segment) * 5;
        expand<true>(v, b, row, price, p[0], p[1], p[2], p[3], p[4]);
    };
    grow_tree(root, ids, base, bias, tree, parents, W - 1, cost);
}

extern "C" int plan_priced(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                           const BF *bias, Id *tree, int *parents, const int *result,
                           const float *terms) {
    price_tree<<<1, W, BYTES, stream>>>(root, ids, base, bias, tree, parents, result, terms);
    return cudaGetLastError();
}

// Live version of the wider-tree counterfactual. Slots are topologically
// ordered, while each accepted chain is at most 32 tokens long.
#include "../../pctree/diagnostics/extend.cu"
#include "../prices.cuh"

static_assert((M == 512 && D == 15) || (M == 128 && D == 31));
constexpr int Chain = 32;
static bool supported(int width) {
    return width == 16 || width == 32 || width == 48 || width == 64;
}

__global__ void write_slots(int width, const Node *nodes, Id *tree, int *parents) {
    int s = threadIdx.x;
    tree[s] = nodes[s].id;
    tree[width + s] = nodes[s].depth;
    parents[s] = nodes[s].parent;
}

__global__ void ancestors(int width, const Id *tree, const int *parents, int *paths) {
    int s = threadIdx.x, p = s;
    for (int j = tree[width + s]; j >= 0; --j) {
        paths[Chain * s + j] = p;
        p = parents[p];
    }
}

template <class Cost>
static int propose_tree(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                        const BF *bias, Id *tree, int *parents, Node *nodes, float *edges,
                        int width, Cost cost) {
    switch (width) {
    case 16:
        extended<16><<<1, W, 0, stream>>>(root, ids, base, bias, nodes, edges, cost);
        break;
    case 32:
        extended<32><<<1, W, 0, stream>>>(root, ids, base, bias, nodes, edges, cost);
        break;
    case 48:
        extended<48><<<1, W, 0, stream>>>(root, ids, base, bias, nodes, edges, cost);
        break;
    case 64:
        extended<64><<<1, W, 0, stream>>>(root, ids, base, bias, nodes, edges, cost);
        break;
    default:
        return -1;
    }
    write_slots<<<1, width, 0, stream>>>(width, nodes, tree, parents);
    return cudaGetLastError();
}

extern "C" int propose(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                       const BF *bias, Id *tree, int *parents, Node *nodes, float *edges,
                       int width) {
    return propose_tree(stream, root, ids, base, bias, tree, parents, nodes, edges, width,
                        StandardCost{});
}

extern "C" int propose_priced(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                              const BF *bias, Id *tree, int *parents, Node *nodes, float *edges,
                              const int *result, const float *terms, int width) {
    if (M != 128 || D != 31 || !result || !terms)
        return -1;
    return propose_tree(stream, root, ids, base, bias, tree, parents, nodes, edges, width,
                        TreePrices{result, terms});
}

extern "C" int index_paths(cudaStream_t stream, const Id *tree, const int *parents, int *paths,
                           int width) {
    if (!supported(width))
        return -1;
    ancestors<<<1, width, 0, stream>>>(width, tree, parents, paths);
    return cudaGetLastError();
}

// Every lane searches two possible children in a 64-slot tree.
__global__ void validate(const Id *tree, const int *parents, const Id *pred, Id *pos, int *lengths,
                         Id *buf, const int *limit, int *result, int *selected, int eos0, int eos1,
                         int width) {
    int lane = threadIdx.x;
    int s = 0, count = 0, start = pos[0], id;
    while (true) {
        id = pred[s];
        if (!lane) {
            selected[count] = s;
            result[count + 1] = id;
        }
        ++count;
        if (count >= Chain || id == eos0 || id == eos1 || start + count >= limit[0])
            break;
        int next = width;
        for (int z = lane; z < width; z += W) {
            if (parents[z] == s && tree[z] == id)
                next = min(next, z);
        }
        s = __reduce_min_sync(ALL, next);
        if (s >= width)
            break;
    }
    for (int j = lane; j < width; j += W)
        pos[j] = start + j + count;
    if (!lane) {
        lengths[1] += count;
        buf[0] = id;
        result[0] = count;
        result[Chain + 1] = start;
    }
}

// A child is always stored after its parent. Copy in increasing index
// order, one independent 16-byte stripe of the same KV vector per thread.
__global__ void move_cache(uint4 *cache, const int *result, const int *selected, int span) {
    auto base = cache + (blockIdx.x * span + result[Chain + 1]) * 128 + threadIdx.x;
    int len = result[0];
    for (int i = 1; i < len; ++i) {
        int src = selected[i];
        if (src != i)
            base[i * 128] = base[src * 128];
    }
}

extern "C" int complete(cudaStream_t stream, const Id *tree, const int *parents, const Id *out,
                        Id *pos, int *lengths, Id *next, const int *limit, int *result,
                        uint4 *cache, int *selected, int span, int a, int b, int width) {
    if (!supported(width))
        return -1;
    validate<<<1, W, 0, stream>>>(tree, parents, out, pos, lengths, next, limit, result, selected,
                                  a, b, width);
    move_cache<<<82, 128, 0, stream>>>(cache, result, selected, span);
    return cudaGetLastError();
}

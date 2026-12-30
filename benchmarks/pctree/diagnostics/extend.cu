// Diagnostic only. Continue the same greedy frontier beyond 32 slots.
// Store large rows in global scratch, keeping one best edge per node in shared memory.
#include "../frontier.cu"
// The first 32 nodes must reproduce the compact tree for every prefix.

struct Node {
    int id, depth, parent, rank;
};

struct StandardCost {
    __device__ __forceinline__ void operator()(const BF *v, const BF *b, float *row, float price,
                                              int) const {
        expand(v, b, row, price, 1.f / 1.4f);
    }
};

template <int SLOTS, class Cost>
__global__ void extended(const Id *root, const Id *ids, const BF *base, const BF *bias, Node *nodes,
                         float *edges, Cost cost) {
    static_assert(SLOTS >= 16 && SLOTS <= 256 && SLOTS % 16 == 0);
    __shared__ int level[SLOTS], token[SLOTS];
    __shared__ float live[SLOTS];
    int lane = threadIdx.x;
    float price = 0;
    int depth = 0, parent = -1, rank = 0;
    for (int i = lane; i < SLOTS; i += W)
        live[i] = CUDART_INF_F;
    __syncwarp();
#pragma unroll 1
    for (int s = 0; s < SLOTS; s++) {
        if (lane == 0) {
            level[s] = depth;
            nodes[s] = {int(s ? ids[(depth - 1) * M + rank] : root[0]), depth, parent, rank};
        }
        if (s == SLOTS - 1)
            break;
        if (depth < D) {
            float *row = edges + s * M;
            cost(base + depth * M, bias + (depth * M + rank) * M, row, price, depth);
            float val;
            int idx;
            cheapest(row, val, idx);
            if (!lane) {
                live[s] = val;
                token[s] = idx;
            }
        }
        __syncwarp();
        float best = CUDART_INF_F;
#pragma unroll
        for (int j = lane; j < SLOTS; j += W)
            best = fminf(best, live[j]);
        price = minimum(best);
        int packed = (D + 1) * SLOTS;
#pragma unroll
        for (int j = lane; j < SLOTS; j += W)
            if (live[j] == price)
                packed = min(packed, level[j] * SLOTS + j);
        packed = __reduce_min_sync(ALL, packed);
        parent = packed % SLOTS;
        depth = packed / SLOTS + 1;
        rank = token[parent];
        __syncwarp();
        float *row = edges + parent * M;
        if (lane == rank % W)
            row[rank] = CUDART_INF_F;
        float next;
        int idx;
        cheapest(row, next, idx);
        if (!lane) {
            live[parent] = next;
            token[parent] = idx;
        }
        __syncwarp();
    }
}
extern "C" int wider(cudaStream_t stream, const Id *root, const Id *ids, const BF *base,
                     const BF *bias, Node *nodes, float *edges) {
    extended<256><<<1, W, 0, stream>>>(root, ids, base, bias, nodes, edges, StandardCost{});
    return cudaGetLastError();
}

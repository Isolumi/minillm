// Replay only. Preserve all 128 real candidates. Slot 128 admits one missing
// token on a recorded continuation. Slots 129..159 are inactive warp padding.
#define PCTREE_SHORTLIST 160
#define PCTREE_DEPTH 31
#include "../../pctree/frontier.cu"
static_assert(M == 160 && D == W - 1 && BYTES <= 48 * 1024);
struct Scorer {
    const Id *answer, *ids;
    const BF *bias;
    const float *terms;
    int include;
    float boost;
    BF *adjusted;
    __device__ void operator()(const BF *base, const BF *edge, float *row, float price,
                               int d) const {
        // A position can have many possible parents. Change only the edge
        // with the recorded predecessor and child, never its siblings.
        int rank = (edge - bias) / M - d * M;
        bool correct_parent = d == 0 || ids[(d - 1) * M + rank] == answer[d];
        const float *p = terms + (d == 0 ? 0 : d < 4 ? 1 : 2) * 5;
#pragma unroll
        for (int j = 0; j < R; j++) {
            int i = threadIdx.x + W * j;
            BF value = base[i];
            if (i == 128 && !include)
                value = BF(-CUDART_INF_F);
            if (boost && correct_parent && ids[d * M + i] == answer[d + 1])
                value = BF(float(value) + boost);
            adjusted[i] = value;
        }
        __syncwarp();
        expand<true>(adjusted, edge, row, price, p[0], p[1], p[2], p[3], p[4]);
        __syncwarp();
    }
};

__global__ void scenarios(const Id *answer, const Id *ids, const BF *base, const BF *bias,
                          const float *terms, const float *design, Id *nodes, int *up, int *steps) {
    __shared__ BF adjusted[M];
    int i = blockIdx.x;
    // One warp per (intervention, previous-pass state). Node IDs, depths and
    // ancestor masks occupy successive rows in the standard planner output.
    auto y = nodes + i * W * 3;
    auto p = up + i * W;
    auto option = design + 2 * (i / 3);
    Scorer scorer{answer, ids, bias, terms + (i % 3) * 15, int(option[0]), option[1], adjusted};
    grow_tree(answer, ids, base, bias, y, p, W - 1, scorer);
    __syncwarp();
    if (!threadIdx.x) {
        int n = 0, tail = 0;
        for (int j = 1; j < W; j++)
            if (p[j] == tail && y[j] == answer[n + 1]) {
                tail = j;
                n++;
            }
        steps[i] = n;
    }
}
extern "C" int replay(cudaStream_t stream, const Id *answer, const Id *ids, const BF *base,
                      const BF *bias, const float *terms, const float *design, Id *nodes, int *up,
                      int *steps, int count) {
    scenarios<<<count, W, BYTES, stream>>>(answer, ids, base, bias, terms, design, nodes, up,
                                           steps);
    return cudaGetLastError();
}

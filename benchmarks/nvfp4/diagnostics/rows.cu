// Keep the same reduction order and depth-32 path stride as the 32-row verifier.
// Only this diagnostic binary offers alternate row counts.
#include "../matrix.cu"

template <int M>
static int one(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
               const unsigned *sw, half *y, int n, int k, float alpha) {
    // Keep at most eight output fragments per warp.
    constexpr int N = M <= 32 ? 32 : 16;
    if (n == 6144 && k == 4096)
        distributed<16, 4096, 4, M><<<n / 16, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if (n == 4096 && k == 4096)
        distributed<N, 4096, 2, M><<<n / N, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if (n == 4096 && k == 12288)
        distributed<N, 12288, 2, M><<<n / N, 256, 0, s>>>(x, sx, w, sw, y, n, alpha);
    else if ((k == 1536 && n == 151936) || (k == 20480 && n == 4096))
        product<M, 16, 8, 1, true><<<n / 16, 256, 0, s>>>(x, sx, w, sw, y, n, k, alpha);
    else if (k == 4096 && n == 10240)
        product<M, 16, 4, 1, true><<<n / 16, 128, 0, s>>>(x, sx, w, sw, y, n, k, alpha);
    else
        return -1;
    return cudaGetLastError();
}

#define CHOOSE(OP)                  \
    do {                            \
        switch (rows) {             \
        case 16: OP(16); break;     \
        case 32: OP(32); break;     \
        case 48: OP(48); break;     \
        case 64: OP(64); break;     \
        default: return -1;         \
        }                           \
    } while (0)

extern "C" int linear_rows(cudaStream_t s, const uint4 *x, const unsigned *sx, const uint4 *w,
                           const unsigned *sw, half *y, int rows, int n, int k, float alpha) {
    if (!(alpha > 0))
        return -1;
#define LINEAR(M) return one<M>(s, x, sx, w, sw, y, n, k, alpha)
    CHOOSE(LINEAR);
#undef LINEAR
}

extern "C" int gate_rows(int rows, cudaStream_t s, const uint4 *x, const unsigned *sx,
                         const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                         float inv, float alpha) {
    if (!(alpha > 0 && inv > 0))
        return -1;
#define GATE(M) fused_mlp<M><<<12288 / 16, 64, 0, s>>>(x, sx, w, sw, bits, scales, inv, alpha)
    CHOOSE(GATE);
#undef GATE
    return cudaGetLastError();
}

extern "C" int tree_rows(int rows, cudaStream_t s, const half *q, const half *k, const half *v,
                         const int64_t *pos, const int64_t *tree, const int *path, unsigned *bits,
                         uint8_t *scales, float inv, int paired) {
    if (!paired || !path || !(inv > 0))
        return -1;
#define ATTEND(M) verifier::attend<2, M><<<4 * M, 32 * verifier::W, 0, s>>>(q, k, v, pos, tree, path, bits, scales, inv)
    CHOOSE(ATTEND);
#undef ATTEND
    return cudaGetLastError();
}

// cuBLASLt FP8 dispatch. Row-major X[M,K], W[N,K], Y[M,N] with 1-element scales.
// One thread, one stream. The pinned choices are validated in native.py.
#include <cstdint>
#include <cstdio>
#include <cublasLt.h>
#include <vector>

struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    std::vector<cublasLtMatmulHeuristicResult_t> choices;
    ~Plan() {
        if (pref)
            cublasLtMatmulPreferenceDestroy(pref);
        for (auto layout : {w, x, y})
            if (layout)
                cublasLtMatrixLayoutDestroy(layout);
        if (desc)
            cublasLtMatmulDescDestroy(desc);
        if (handle)
            cublasLtDestroy(handle);
    }
};
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        auto ret = (expr);                                                                         \
        if (ret != CUBLAS_STATUS_SUCCESS) {                                                        \
            std::fprintf(stderr, "cuBLASLt status %d at line %d\n", int(ret), __LINE__);           \
            return -int(ret);                                                                      \
        }                                                                                          \
    } while (0)

static int set_scales(Plan *p, const float *xs, const float *ws) {
    CHECK(cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws,
                                         sizeof(ws)));
    CHECK(cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs,
                                         sizeof(xs)));
    return 0;
}
static int make_plan(Plan **out, int M, int N, int K, cudaDataType_t dtype, const float *xs,
                     const float *ws, uint64_t size) {
    auto p = *out = new Plan;
    CHECK(cublasLtCreate(&p->handle));
    CHECK(cublasLtMatmulDescCreate(&p->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                         sizeof(trans)));
    int8_t fast = 1;
    CHECK(cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast,
                                         sizeof(fast)));
    if (auto rc = set_scales(p, xs, ws))
        return rc;
    CHECK(cublasLtMatrixLayoutCreate(&p->w, CUDA_R_8F_E4M3, K, N, K));
    CHECK(cublasLtMatrixLayoutCreate(&p->x, CUDA_R_8F_E4M3, K, M, K));
    CHECK(cublasLtMatrixLayoutCreate(&p->y, dtype, N, M, N));
    CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &size, sizeof(size)));
    constexpr int count = 48;
    cublasLtMatmulHeuristicResult_t choices[count]{};
    int found = 0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(p->handle, p->desc, p->w, p->x, p->y, p->y, p->pref, count,
                                         choices, &found));
    for (int i = 0; i < found; ++i)
        if (choices[i].state == CUBLAS_STATUS_SUCCESS && choices[i].workspaceSize <= size)
            p->choices.push_back(choices[i]);
    return int(p->choices.size());
}
extern "C" int init_plan(Plan **out, int M, int N, int K, int bf, const float *xs, const float *ws,
                         uint64_t size) {
    return make_plan(out, M, N, K, bf ? CUDA_R_16BF : CUDA_R_16F, xs, ws, size);
}
// Per-row prompt scales are applied by the next kernel. Rounding this
// intermediate result to 16 bits would change the prompt and its KV cache.
extern "C" int init_prefill(Plan **out, int M, int N, int K, const float *xs, const float *ws,
                            uint64_t size) {
    return make_plan(out, M, N, K, CUDA_R_32F, xs, ws, size);
}
extern "C" int describe(Plan *p, int n, int *values) {
    if (n < 0 || n >= int(p->choices.size()))
        return -1;
    auto &a = p->choices[n];
    for (auto field :
         {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
          CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION}) {
        size_t bytes = 0;
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&a.algo, field, values, sizeof(int), &bytes));
        ++values;
    }
    *values = int(a.workspaceSize);
    return 0;
}
extern "C" int project_fp8(Plan *p, int n, const void *x, const void *w, const float *xs,
                           const float *ws, void *out, void *scratch, cudaStream_t stream) {
    if (n < 0 || n >= int(p->choices.size()))
        return -1;
    if (auto rc = set_scales(p, xs, ws))
        return rc;
    auto &a = p->choices[n];
    float alpha = 1, beta = 0;
    CHECK(cublasLtMatmul(p->handle, p->desc, &alpha, w, p->w, x, p->x, &beta, out, p->y, out, p->y,
                         &a.algo, scratch, a.workspaceSize, stream));
    return 0;
}
extern "C" void destroy_plan(Plan *p) { delete p; }

// Fixed 32-row Qwen schedule. CUDA may start a consumer once all producer
// blocks have issued a trigger. Consumers wait for the preceding grid
// before reading its output. They may read weights or older residuals first.
// Rotation -> attention is a regular stream dependency. Each pass starts
// with a cached QKV lookup, which is also an ordinary producer.
// A runtime that serializes the launches still computes the same result.
namespace staged {
template <class Kernel, class... Args>
int launch(cudaStream_t stream, unsigned blocks, unsigned threads, Kernel kernel, Args... args) {
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(threads);
    cfg.attrs = &dependency;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <int N, int K, int Unroll, class Scales>
__global__ void product(const uint4 *x, const unsigned *sx, const uint4 *w, Scales sw, half *y,
                        int n, float alpha) {
    distributed_impl<N, K, Unroll, 32, true>(x, sx, w, sw, y, n, alpha);
}

} // namespace staged

template <class Scales, bool Refine = true>
__global__ void fused_mlp_staged(const uint4 *x, const unsigned *sx, const uint4 *w, Scales sw,
                                 unsigned *bits, uint8_t *scales, float inv, float alpha) {
    fused_mlp_impl<32, Refine, true>(x, sx, w, sw, bits, scales, inv, alpha);
}

extern "C" int staged_norm(int qkv, cudaStream_t stream, const Block<half> *x, const Block<half> *r,
                           const Block<half> *w, Block<half> *sum, unsigned *bits, uint8_t *scales,
                           float inv, const char *data) {
    if (!r || !data || !(inv > 0) || (qkv != 0 && qkv != 1))
        return -1;
    auto op = qkv ? normalize<true, half, false, false, Prefetch::QKV, true>
                  : normalize<true, half, true, false, Prefetch::Gate, true>;
    return staged::launch(stream, 32, 256, op, x, r, w, sum, bits, scales, inv, data);
}

// DSpine uses BF16 residuals and skips the verifier's activation scale refinement.
// Its QKV follows a bridge. Only the gate input adds an FP16 projection result.
extern "C" int staged_draft_norm(int qkv, cudaStream_t stream, const Block<__nv_bfloat16> *x,
                                 const Block<half> *r, const Block<__nv_bfloat16> *w,
                                 Block<__nv_bfloat16> *sum, unsigned *bits, uint8_t *scales,
                                 float inv, const char *data) {
    if (!data || !(inv > 0) || (qkv != 0 && qkv != 1) || (qkv == 0) != bool(r))
        return -1;
    auto op = qkv ? normalize<false, __nv_bfloat16, false, false, Prefetch::QKV, true>
                  : normalize<true, __nv_bfloat16, false, false, Prefetch::Gate, true>;
    return staged::launch(stream, 32, 256, op, x, r, w, sum, bits, scales, inv, data);
}

extern "C" int staged_project(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                              const uint4 *w, const unsigned *sw, half *y, int m, int n, int k,
                              float alpha) {
    if (m != 32 || !(alpha > 0))
        return -1;
    using staged::launch;
    if (n == 6144 && k == 4096) {
        if (compact)
            return launch(s, 384, 256, staged::product<16, 4096, 4, PackedScales>, x, sx, w,
                          PackedScales{sw}, y, n, alpha);
        return launch(s, 384, 256, staged::product<16, 4096, 4, const unsigned *>, x, sx, w, sw, y,
                      n, alpha);
    }
    if (n == 4096 && k == 4096) {
        if (compact)
            return launch(s, 128, 256, staged::product<32, 4096, 8, PackedScales>, x, sx, w,
                          PackedScales{sw}, y, n, alpha);
        return launch(s, 128, 256, staged::product<32, 4096, 2, const unsigned *>, x, sx, w, sw, y,
                      n, alpha);
    }
    if (n == 4096 && k == 12288) {
        if (compact)
            return launch(s, 128, 256, staged::product<32, 12288, 8, StripedDown>, x, sx, w,
                          StripedDown{sw}, y, n, alpha);
        return launch(s, 128, 256, staged::product<32, 12288, 2, const unsigned *>, x, sx, w, sw, y,
                      n, alpha);
    }
    return -1;
}

template <bool Refine>
int launch_gate(int compact, cudaStream_t stream, const uint4 *x, const unsigned *sx, const uint4 *w,
                const unsigned *sw, unsigned *bits, uint8_t *scales, float inv, float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    if (compact)
        return staged::launch(stream, 768, 64, fused_mlp_staged<PackedScales, Refine>, x, sx, w,
                              PackedScales{sw}, bits, scales, inv, alpha);
    return staged::launch(stream, 768, 64, fused_mlp_staged<const unsigned *, Refine>, x, sx, w, sw,
                          bits, scales, inv, alpha);
}

extern "C" int staged_gate(int compact, cudaStream_t stream, const uint4 *x, const unsigned *sx,
                           const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                           float inv, float alpha) {
    return launch_gate<true>(compact, stream, x, sx, w, sw, bits, scales, inv, alpha);
}

extern "C" int staged_draft_gate(int compact, cudaStream_t stream, const uint4 *x, const unsigned *sx,
                                 const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                                 float inv, float alpha) {
    return launch_gate<false>(compact, stream, x, sx, w, sw, bits, scales, inv, alpha);
}

extern "C" int staged_rotary(cudaStream_t stream, const verifier::Four *x, const verifier::Four *qs,
                             const verifier::Four *ks, const verifier::Four *cosine,
                             const verifier::Four *sine, const int64_t *pos, verifier::Four *q,
                             verifier::Four *k, verifier::Four *v, const char *out) {
    if (!out)
        return -1;
    return staged::launch(stream, 96, 512, verifier::rotary<true, true, verifier::Four, verifier::Four>,
                          x, qs, ks, cosine, sine, pos, q, k, v, out);
}

extern "C" int staged_attention(cudaStream_t stream, const half *q, const half *k, const half *v,
                                const int64_t *pos, const int64_t *tree, const int *path,
                                unsigned *bits, uint8_t *scales, float inv, const char *out) {
    if (!out || !(inv > 0))
        return -1;
    verifier::attend<2, 32, true, true, true>
        <<<128, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, path, bits, scales, inv, out);
    return cudaGetLastError();
}

extern "C" int match_paths(cudaStream_t stream, const int64_t *tree, const int64_t *pos, int *plan) {
    verifier::match_paths<<<33, 32, 0, stream>>>(tree, pos, plan);
    return cudaGetLastError();
}

extern "C" int matched_attention(cudaStream_t stream, const half *q, const half *k, const half *v,
                                 const int64_t *pos, const int64_t *tree, const int *plan,
                                 unsigned *bits, uint8_t *scales, float inv, const char *out) {
    if (!out || !plan || !(inv > 0))
        return -1;
    verifier::attend<2, 32, true, true, true, true>
        <<<128, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, plan, bits, scales, inv, out);
    return cudaGetLastError();
}

// DSpine's 32 rows form one causal chain. Two queries can always
// share their keys and values. Each query masks its own future.
namespace draft {
constexpr int AttentionWarps = 8;
__global__ void attend(const __nv_bfloat16 *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v,
                       const int64_t *pos, unsigned *bits, uint8_t *scales, float inv,
                       const char *out) {
    verifier::attention<2, 32, true, true, true, false, AttentionWarps>(
        q, k, v, pos, nullptr, nullptr, bits, scales, inv, out);
}
} // namespace draft

extern "C" int draft_rotary(cudaStream_t stream, const void *input, const verifier::DraftFour *qs,
                            const verifier::DraftFour *ks, const verifier::DraftFour *cosine,
                            const verifier::DraftFour *sine, const int64_t *pos, verifier::DraftFour *q,
                            verifier::DraftFour *k, verifier::DraftFour *v, const char *out, int bf16) {
    if (!out || (bf16 != 0 && bf16 != 1))
        return -1;
    using BF = verifier::DraftFour;
    using FP = verifier::Four;
    if (bf16)
        return staged::launch(stream, 192, 256, verifier::rotary<true, true, BF, BF>,
                              static_cast<const BF *>(input), qs, ks, cosine, sine, pos, q, k, v, out);
    return staged::launch(stream, 192, 256, verifier::rotary<true, true, FP, BF>,
                          static_cast<const FP *>(input), qs, ks, cosine, sine, pos, q, k, v, out);
}

extern "C" int draft_attention(cudaStream_t stream, const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                               const __nv_bfloat16 *v, const int64_t *pos, unsigned *bits,
                               uint8_t *scales, float inv, const char *out) {
    if (!out || !(inv > 0))
        return -1;
    draft::attend<<<128, 32 * draft::AttentionWarps, 0, stream>>>(
        q, k, v, pos, bits, scales, inv, out);
    return cudaGetLastError();
}

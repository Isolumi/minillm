// A separate experiment. The FP4 weights and FP8 scales consumed by the
// tensor cores must agree bit for bit with the *refitted* uncompressed model.
#include "../feedback.cu"
#include "../matrix.cu"

namespace {
struct Table {
    const unsigned *data;
    uint4 values;

    __device__ __forceinline__ unsigned expand(unsigned indices) const {
        // permute uses three selector bits per byte. The fourth chooses
        // between the lower and upper eight entries in this projection.
        unsigned selectors = (indices & 15u) | ((indices >> 4) & 240u) | ((indices >> 8) & 0xf00u) |
                             ((indices >> 12) & 0xf000u);
        unsigned a = __byte_perm(values.x, values.y, selectors);
        unsigned b = __byte_perm(values.z, values.w, selectors);
        unsigned mask = ((indices >> 3) & 0x01010101u) * 255u;
        return (a & ~mask) | (b & mask);
    }

    __device__ __forceinline__ uint2 read(int tile, int group) const {
        unsigned v;
        asm volatile("ld.global.L1::evict_first.L2::cache_hint.u32 %0,[%1],%2;"
                     : "=r"(v)
                     : "l"(data + tile * 8 + group), "l"(stream_policy()));
        return make_uint2(expand(v), expand(v >> 4));
    }
};

__global__ void paired_gate(const uint4 *x, const unsigned *sx, const uint4 *w, Table sw,
                            unsigned *bits, uint8_t *scales, float inv, float alpha) {
    fused_mlp_impl<32>(x, sx, w, sw, bits, scales, inv, alpha);
}

__global__ void down(const uint4 *x, const unsigned *sx, const uint4 *w, Table sw, half *y,
                     float alpha) {
    distributed_impl<32, 12288, 2, 32>(x, sx, w, sw, y, 4096, alpha);
}

__global__ void refit(float *w, const float *r, float *e, unsigned *out, uint8_t *scales, int n,
                      int k, int start, int block, int offset, float inv, uint4 table) {
    solve_group<16, true>(w, r, e, out, scales, n, k, start, block, offset, inv, table);
}
} // namespace

extern "C" int levels_gate(unsigned a, unsigned b, unsigned c, unsigned d, cudaStream_t s,
                           const uint4 *x, const unsigned *sx, const uint4 *w, const unsigned *sw,
                           unsigned *bits, uint8_t *scales, float inv, float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    Table t{sw, make_uint4(a, b, c, d)};
    paired_gate<<<12288 / 16, 64, 0, s>>>(x, sx, w, t, bits, scales, inv, alpha);
    return cudaGetLastError();
}

extern "C" int levels_down(unsigned a, unsigned b, unsigned c, unsigned d, cudaStream_t s,
                           const uint4 *x, const unsigned *sx, const uint4 *w, const unsigned *sw,
                           half *y, int m, int n, int k, float alpha) {
    if (!(alpha > 0) || m != 32 || n != 4096 || k != 12288)
        return -1;
    Table t{sw, make_uint4(a, b, c, d)};
    down<<<4096 / 32, 256, 0, s>>>(x, sx, w, t, y, alpha);
    return cudaGetLastError();
}

extern "C" int levels_fit(unsigned a, unsigned b, unsigned c, unsigned d, cudaStream_t stream,
                          float *w, const float *r, float *e, unsigned *out, uint8_t *scales, int n,
                          int k, int start, int block, int offset, float inv) {
    if (n <= 0 || k <= 0 || inv <= 0 || n % 8 || k % 64 || start % 16 || start < 0 || start >= k ||
        offset < 0 || offset + 16 > block)
        return -1;
    refit<<<n / 8, 128, 0, stream>>>(w, r, e, out, scales, n, k, start, block, offset, inv,
                                     make_uint4(a, b, c, d));
    return cudaGetLastError();
}

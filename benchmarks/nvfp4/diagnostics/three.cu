// This refits a different verifier. Only the unpacking and the ordinary
// E2M1 execution of those same eight levels are expected to be bit-identical.
#include "../feedback.cu"
#include "../matrix.cu"

namespace {
template <Levels Mode>
__global__ void refit_mlp(float *w, const float *r, float *e, unsigned *out, uint8_t *scales, int n,
                          int k, int start, int block, int offset, float inverse) {
    solve_group<Mode == Levels::Dual ? 32 : 16, false, Mode>(
        w, r, e, out, scales, n, k, start, block, offset, inverse, {});
}

// A nibble retains bits 0, 1 and 3. Its unused bit 2 carries part of a
// fourth word. The narrowed alphabet uses negative zero's code for -2.
template <bool Dual> __device__ __forceinline__ unsigned expand(unsigned v) {
    unsigned u = v & 0xbbbbbbbb;
    // Restore primary E2M1 magnitudes 4, 1, 6 and 7 from indices 0..3.
    if constexpr (Dual)
        return u | ((~(u << 2) | (u << 1)) & 0x44444444);
    // Adding 3 sets bit 2 iff the two magnitude bits were nonzero.
    // No carry crosses a nibble. Set bit 2 only for the 1000 pattern.
    return u | ((u >> 1) & ~(u + 0x33333333u) & 0x44444444u);
}

template <bool Dual>
__device__ __forceinline__ uint4 unpack(unsigned a, unsigned b, unsigned c) {
    constexpr unsigned bit = 0x44444444;
    unsigned d = ((a & bit) >> 2) | ((b & bit) >> 1) | ((c & bit) << 1);
    return make_uint4(expand<Dual>(a), expand<Dual>(b), expand<Dual>(c), expand<Dual>(d));
}

// The alternate table uses 3 instead of 4 and 5 instead of 6. The two
// odd magnitudes, 1 and 7, do not change. There is no inter-nibble borrow.
__device__ __forceinline__ unsigned alternate(unsigned v, unsigned scales, unsigned mask) {
    return v - ((scales & mask) ? ~v & 0x11111111u : 0u);
}

template <bool Compact, Levels Mode = Levels::Narrow>
struct Three : std::conditional_t<Mode == Levels::Narrow, PairedTiles, PreloadedPair> {
    static constexpr bool Dual = Mode == Levels::Dual;
    static_assert(!Compact || Mode == Levels::Narrow);
    const unsigned *scales;

    template <bool Gate>
    __device__ __forceinline__ void fetch(const uint4 *w, int tiles, int z, int lane,
                                          uint4 (&bits)[2], uint2 (&factors)[2]) const {
        int pair = blockIdx.x * tiles + z;
        if constexpr (!Gate && Compact)
            pair = ((z / 16) * 128 + blockIdx.x) * 16 + z % 16;
        if constexpr (Mode != Levels::Narrow) {
            constexpr int grid = Gate ? 768 : 128;
            pair = ((z / 8) * grid + blockIdx.x) * 8 + z % 8;
        }
        // Two tiles of 16 x 64 values take 768 bytes. Each lane reads
        // 16 bytes from the first plane and 8 from the second.
        auto p = reinterpret_cast<const unsigned *>(w) + 192 * pair;
        uint4 a = once<true>(reinterpret_cast<const uint4 *>(p) + lane);
        uint2 b = read_scales<true>(reinterpret_cast<const uint2 *>(p + 128) + lane);
        bits[0] = unpack<Mode != Levels::Narrow>(a.x, a.y, b.x);
        bits[1] = unpack<Mode != Levels::Narrow>(a.z, a.w, b.y);
        int group = lane / 4;
        if constexpr (Compact) {
            PackedScales{scales}.read_pair<Gate>(factors, pair, group);
        } else if constexpr (Mode == Levels::Fixed || (Dual && !Gate)) {
            // One vector holds both columns' scale bytes for this group of lanes.
            uint4 v = once<true>(reinterpret_cast<const uint4 *>(scales + pair * 32) + group);
            factors[0] = make_uint2(v.x, v.y);
            factors[1] = make_uint2(v.z, v.w);
        } else {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int col = Gate ? blockIdx.x + j * 768 : blockIdx.x * 2 + j;
                auto base = scales + (col * tiles + z) * 16;
                factors[j] = read_scales<true>(reinterpret_cast<const uint2 *>(base) + group);
            }
        }
        if constexpr (Dual) {
            // Each pair of lanes covers two sets of rows, with scales for
            // the second K half two bytes above the first in each word.
            unsigned mask = 0x80u << (4 * (lane & 2));
#pragma unroll
            for (int j = 0; j < 2; j++) {
                auto f = factors[j];
                bits[j].x = alternate(bits[j].x, f.x, mask);
                bits[j].y = alternate(bits[j].y, f.y, mask);
                bits[j].z = alternate(bits[j].z, f.x, mask << 16);
                bits[j].w = alternate(bits[j].w, f.y, mask << 16);
                factors[j] = make_uint2(f.x & 0x7f7f7f7fu, f.y & 0x7f7f7f7fu);
            }
        }
    }
};

template <Levels Mode>
int fit(cudaStream_t s, float *w, const float *r, float *e, unsigned *out, uint8_t *scales,
        int n, int k, int start, int block, int offset, float inv) {
    if (n <= 0 || k <= 0 || !(inv > 0) || n % 16 || k % 64 || start % 16 || start < 0 ||
        start >= k || offset < 0 || offset + 16 > block)
        return -1;
    constexpr int rows = Mode == Levels::Dual ? 4 : 8;
    refit_mlp<Mode><<<n / rows, 128, 0, s>>>(w, r, e, out, scales, n, k, start, block, offset, inv);
    return cudaGetLastError();
}
} // namespace

extern "C" int three_fit(cudaStream_t s, float *w, const float *r, float *e, unsigned *out,
                         uint8_t *scales, int n, int k, int start, int block, int offset, float inv) {
    return fit<Levels::Narrow>(s, w, r, e, out, scales, n, k, start, block, offset, inv);
}

extern "C" int dual_fit(cudaStream_t s, float *w, const float *r, float *e, unsigned *out,
                        uint8_t *scales, int n, int k, int start, int block, int offset, float inv) {
    return fit<Levels::Dual>(s, w, r, e, out, scales, n, k, start, block, offset, inv);
}

extern "C" int fixed_fit(cudaStream_t s, float *w, const float *r, float *e, unsigned *out,
                         uint8_t *scales, int n, int k, int start, int block, int offset, float inv) {
    return fit<Levels::Fixed>(s, w, r, e, out, scales, n, k, start, block, offset, inv);
}

extern "C" int three_norm(int qkv, cudaStream_t s, const Block<half> *x, const Block<half> *r,
                          const Block<half> *w, Block<half> *sum, unsigned *bits, uint8_t *scales,
                          float inv, const char *data) {
    if (qkv || !r || !data || !(inv > 0))
        return -1;
    auto kernel = normalize<true, half, true, false, Prefetch::PairedGate, true>;
    return staged::launch(s, 32, 256, kernel, x, r, w, sum, bits, scales, inv, data);
}

extern "C" int three_gate(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                          const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                          float inv, float alpha) {
    if (!(inv > 0 && alpha > 0))
        return -1;
    if (compact)
        return staged::launch(s, 768, 64, fused_mlp_staged<Three<true>>, x, sx, w,
                              Three<true>{{}, sw}, bits, scales, inv, alpha);
    return staged::launch(s, 768, 64, fused_mlp_staged<Three<false>>, x, sx, w,
                          Three<false>{{}, sw}, bits, scales, inv, alpha);
}

extern "C" int three_down(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                          const uint4 *w, const unsigned *sw, half *y, int m, int n, int k,
                          float alpha) {
    if (m != 32 || n != 4096 || k != 12288 || !(alpha > 0))
        return -1;
    if (compact)
        return staged::launch(s, 128, 256, staged::product<32, 12288, 8, Three<true>>, x, sx, w,
                              Three<true>{{}, sw}, y, n, alpha);
    return staged::launch(s, 128, 256, staged::product<32, 12288, 8, Three<false>>, x, sx, w,
                          Three<false>{{}, sw}, y, n, alpha);
}

extern "C" int dual_gate_v2(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                         const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                         float inv, float alpha) {
    if (compact || !(inv > 0 && alpha > 0))
        return -1;
    using Dual = Three<false, Levels::Dual>;
    return staged::launch(s, 768, 64, fused_mlp_staged<Dual>, x, sx, w, Dual{{}, sw}, bits, scales,
                          inv, alpha);
}

extern "C" int dual_down_v2(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                         const uint4 *w, const unsigned *sw, half *y, int m, int n, int k,
                         float alpha) {
    if (compact || m != 32 || n != 4096 || k != 12288 || !(alpha > 0))
        return -1;
    using Dual = Three<false, Levels::Dual>;
    return staged::launch(s, 128, 256, staged::product<32, 12288, 12, Dual>, x, sx, w, Dual{{}, sw},
                          y, n, alpha);
}

extern "C" int fixed_gate(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                          const uint4 *w, const unsigned *sw, unsigned *bits, uint8_t *scales,
                          float inv, float alpha) {
    if (compact || !(inv > 0 && alpha > 0))
        return -1;
    using Wide = Three<false, Levels::Fixed>;
    return staged::launch(s, 768, 64, fused_mlp_staged<Wide>, x, sx, w, Wide{{}, sw},
                          bits, scales, inv, alpha);
}

extern "C" int fixed_down(int compact, cudaStream_t s, const uint4 *x, const unsigned *sx,
                          const uint4 *w, const unsigned *sw, half *y, int m, int n, int k,
                          float alpha) {
    if (compact || m != 32 || n != 4096 || k != 12288 || !(alpha > 0))
        return -1;
    using Wide = Three<false, Levels::Fixed>;
    return staged::launch(s, 128, 256, staged::product<32, 12288, 12, Wide>, x, sx, w,
                          Wide{{}, sw}, y, n, alpha);
}

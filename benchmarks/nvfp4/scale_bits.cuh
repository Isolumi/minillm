// Each pair of 16x64 weight tiles has 128 E4M3 scales. If every
// scale byte starts with 01, the remaining bits fit in 24 words.
// See pack_six in matrix.py for the matching load-time layout.
struct PackedScales {
    const unsigned *data;
    static constexpr unsigned ones = 0x40404040, mask = 0x3f3f3f3f, low = 0x03030303,
                              high = 0x3c3c3c3c;

    __device__ static __forceinline__ unsigned load(const unsigned *p) {
        unsigned v;
        asm volatile("ld.global.L1::evict_first.L2::cache_hint.u32 %0,[%1],%2;"
                     : "=r"(v)
                     : "l"(p), "l"(stream_policy()));
        return v;
    }

    // QKV has one 16-column tile per CTA. Consecutive K tiles share
    // the last eight words, selecting the low or high nibble per byte.
    __device__ __forceinline__ uint2 read(int pos, int group) const {
        auto p = data + 24 * (pos / 2) + group;
        unsigned a = load(p + 8 * (pos & 1));
        unsigned b = load(p + 16) >> (4 * (pos & 1));
        return make_uint2((a & mask) | ones, ((a >> 6) & low) | ((b << 2) & high) | ones);
    }

    // All other projections read two tiles together. Give gate/up a
    // paired load. For out/down the 5090 sweep favors separate words.
    template <bool Gate>
    __device__ __forceinline__ void read_pair(uint2 (&v)[2], int pair, int group) const {
        const unsigned *p = data + 24 * pair;
        unsigned a, b;
        if constexpr (Gate) {
            auto w = read_scales<true>(reinterpret_cast<const uint2 *>(p) + group);
            a = w.x;
            b = w.y;
        } else {
            a = load(p + group);
            b = load(p + 8 + group);
        }
        unsigned rem = load(p + 16 + group);
        v[0] = make_uint2((a & mask) | ones, ((a >> 6) & low) | ((rem << 2) & high) | ones);
        v[1] = make_uint2((b & mask) | ones, ((b >> 6) & low) | ((rem >> 2) & high) | ones);
    }
};

// One block handles one or two nodes of one GQA group. Its warps
// split the prefix into 16-key tiles in *logical* order. A depth-d query
// reads exactly the committed prefix and d+1 entries on its branch.
// Included after the 16-value NVFP4 encoder in matrix.cu.
namespace verifier {
constexpr int W = 4;
using ID = int64_t;
constexpr unsigned FULL = ~0u;

template <class T>
__device__ __forceinline__ void dot(float4 &d, uint4 a, uint2 b) {
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, __nv_bfloat16>);
    if constexpr (std::is_same_v<T, half>)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void copy16(uint4 *dest, const uint4 *src) {
    unsigned addr = __cvta_generic_to_shared(dest);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(addr), "l"(src) : "memory");
}
template <bool T> __device__ __forceinline__ uint4 readtile(const uint4 *p) {
    uint4 r;
    unsigned addr = __cvta_generic_to_shared(p);
    if constexpr (T)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "r"(addr)
                     : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "r"(addr)
                     : "memory");
    return r;
}
template <class T> __device__ __forceinline__ unsigned pair_bits(float a, float b) {
    if constexpr (std::is_same_v<T, half>) {
        __half2_raw u = __floats2half2_rn(a, b);
        return unsigned(u.x) | (unsigned(u.y) << 16);
    } else {
        __nv_bfloat162_raw u = __floats2bfloat162_rn(a, b);
        return unsigned(u.x) | (unsigned(u.y) << 16);
    }
}
// Shuffle a 16-by-8 probability fragment into the B operands for V.T @ P.
__device__ __forceinline__ unsigned transpose(unsigned a, int g, int u) {
    int i = (2 * u) * 4 + (g / 2);
    unsigned x = __shfl_sync(FULL, a, i);
    unsigned y = __shfl_sync(FULL, a, i + 4);
    return __byte_perm(x, y, g & 1 ? 0x7632 : 0x5410);
}
__device__ __forceinline__ int physical(int logical, int n, int end, const int *path) {
    if (logical >= end)
        return 0;
    if (logical < n || !path)
        return logical;
    return n + path[logical - n];
}

// One plan per tree, reused by all 36 layers and eight KV heads. The
// first 64 words hold 16 int4 descriptors. Each of the 32 remaining
// rows maps a partial prefix tile and the visible branch to KV slots.
constexpr int STRIDE = 64;
__global__ void match_paths(const ID *tree, const ID *pos, int *plan) {
    int lane = threadIdx.x, row = blockIdx.x, n = pos[0];
    if (row < 32) {
        unsigned path = unsigned(tree[64 + row]);
        int start = n & 15, count = __popc(path);
        int *dest = plan + STRIDE * (row + 1);
        if (lane < start)
            dest[lane] = n - start + lane;
        if ((path >> lane) & 1u)
            dest[start + __popc(path & ((1u << lane) - 1))] = n + lane;
        // Padding must point at a finite value even in masked columns.
        for (int i = lane; i < STRIDE; i += 32)
            if (i >= start + count)
                dest[i] = 0;
        return;
    }

    // Parents precede children. Walk from the largest free slot toward
    // the root, preferring the nearest unpaired ancestor. Two unrelated
    // nodes can still share full prefix tiles and split on the suffix.
    unsigned mask = unsigned(tree[64 + lane]), remaining = FULL, singles = 0;
    int next = 0, first = 0, second = 0;
#pragma unroll 1
    while (remaining) {
        int child = 31 - __clz(remaining);
        remaining &= ~(1u << child);
        unsigned available = __shfl_sync(FULL, mask, child) & remaining;
        if (available) {
            int parent = 31 - __clz(available);
            remaining &= ~(1u << parent);
            if (lane == next) {
                first = parent;
                second = child;
            }
            ++next;
        } else {
            singles |= 1u << child;
        }
    }
    bool shared = lane < next;
#pragma unroll 1
    while (singles) {
        int a = __ffs(singles) - 1;
        singles &= singles - 1;
        int b = __ffs(singles) - 1;
        singles &= singles - 1;
        if (lane == next) {
            first = a;
            second = b;
        }
        ++next;
    }
    if (lane < 16) {
        int a = int(tree[32 + first]) + 1, b = int(tree[32 + second]) + 1;
        int lengths = a | (b << 8) | (int(shared) << 16);
        reinterpret_cast<int4 *>(plan)[lane] = make_int4(first, second, n, lengths);
    }
}

// Warps work on disjoint 16-token chunks of one causal sequence.
// K @ Q.T produces 16 rows of scores for four query heads that share a
// KV head. Use the remaining four columns for the next node when paired.
// This halves the reads of the common prefix. At the branch point each
// query still reads its own ancestors in its original reduction order.
template <int Nodes, int M, bool Ancestors, bool Prefix, bool Cache,
          bool Matched = false, int Warps = W, class T, int Buffers>
__device__ __forceinline__ float4 stripe(
    const T *__restrict__ q, const T *__restrict__ key, const T *__restrict__ value,
    const ID *pos, const ID *tree, const int *path, int row, int h, int warp,
    uint4 (&tile)[Buffers][256], float4 (&accum)[8], int4 pair = {}) {
    int lane = threadIdx.x % 32, g = lane / 4, u = lane % 4;
    // A null index denotes a chain, used for causal replay and DSpine proposals.
    int n = Matched ? pair.z : int(pos[0]);
    int other = Matched ? pair.y : row + 1;
    auto length = [&](int r) { return n + (path ? int(tree[M + r]) : r) + 1; };
    int first = Matched ? n + (pair.w & 255) : length(row);
    int second = Matched ? n + ((pair.w >> 8) & 255) : (Nodes == 2 ? length(other) : first);
    int extent = max(first, second);
    // For an ancestor and a descendant the longer path contains both
    // prefixes. The shorter node still masks everything past its own
    // end. Topological order rules out the reverse relationship.
    bool share = false;
    if constexpr (Matched) {
        static_assert(Nodes == 2 && M == 32 && Ancestors && Prefix);
        share = (pair.w >> 16) != 0;
    } else if constexpr (Ancestors) {
        static_assert(Nodes == 2);
        share = !path || (first < second && path[32 * other + first - n - 1] == row);
    }
    int query = Nodes == 2 && g >= 4 ? other : row;
    auto ks = reinterpret_cast<const uint4 *>(key + 128 * h);
    auto vs = reinterpret_cast<const uint4 *>(value + 128 * h);
    auto qq = reinterpret_cast<const unsigned *>(q + (query * 32 + h * 4 + g % 4) * 128);
    uint2 qb[8];
#pragma unroll
    for (int d = 0; d < 8; d++)
        qb[d] = make_uint2(qq[8 * d + u], qq[8 * d + 4 + u]);
    float mx = -1e30f, my = -1e30f, sx = 0, sy = 0;

    // Alternate key and value copies. wait_group 1 lets the second copy
    // proceed during the first MMA. Rotate each row in shared memory so
    // ldmatrix sees distinct banks. A masked value must be finite, even
    // with a zero probability. Use row zero outside the visible sequence.
    auto load = [&](int base, int buf, const uint4 *src, int branch, bool full) {
        if (full || base < extent) {
            int end = branch || share ? second : first;
            int source_row = branch || share ? other : row;
            const int *map = path ? path + 32 * source_row : nullptr;
            // On a branch tile each half warp needs the same physical row.
            // Look up all 16 rows together, then broadcast two at a time.
            int slot = 0;
            if constexpr (Prefix && !Matched)
                if (!full && base + 16 > n)
                    slot = physical(base + lane, n, end, map);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int j = i * 2 + lane / 16, c = lane % 16;
                int idx = base + j;
                if (!full && base + 16 > n) {
                    if constexpr (Matched)
                        idx = path[STRIDE * (1 + source_row) + base - (n & ~15) + j];
                    else if constexpr (Prefix)
                        idx = __shfl_sync(FULL, slot, j);
                    else
                        idx = physical(idx, n, end, map);
                }
                int at = (j * 16) + (c ^ (j & 7));
                auto source = src + 128 * idx + c;
                if constexpr (Cache) {
                    unsigned addr = __cvta_generic_to_shared(&tile[buf][at]);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                                 : : "r"(addr), "l"(source) : "memory");
                } else {
                    copy16(&tile[buf][at], source);
                }
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    load(16 * warp, 1, ks, 0, false);

    static_assert(Buffers == 2 || (Buffers == 3 && Prefix));
    constexpr int Primed = -2; // Last K and V in slots 1 and 0.
    auto update = [&](int base, int branch, bool full, int stage = -1) {
        // Two buffers stream K then V. With three, a full prefix tile
        // already has both in flight. Request the next K before the dot
        // and reuse the current K buffer for the next V.
        const bool ahead = Buffers == 3 && stage >= 0;
        int keys = ahead ? (stage + 1) % 3 : 1;
        int values = ahead ? stage : 0;
        // With separate paths, visit the branch tile for each node
        // and update only its four MMA columns in that iteration.
        bool split = !full && Nodes == 2 && !share && base + 16 > n;
        int next_branch = split ? 1 - branch : 0;
        int next = next_branch ? base : base + Warps * 16;
        bool active = !split || branch == u / 2;
        int end = active ? (u < 2 ? first : second) : 0;
        if (ahead)
            load(next, (stage + 2) % 3, ks, 0, true);
        else if (stage != Primed)
            load(base, 0, vs, branch, full);
        float4 score = {};
        if (ahead)
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
#pragma unroll
        for (int d = 0; d < 8; d++) {
            int i = lane % 16;
            auto k = readtile<false>(&tile[keys][16 * i + ((2 * d + lane / 16) ^ (i & 7))]);
            dot<T>(score, k, qb[d]);
        }
        __syncwarp();
        if (!ahead)
            load(next, 1, ks, next_branch, full);
        else
            load(next, keys, vs, 0, true);
        // Keep each warp's running maximum, denominator and numerator.
        // The scale folds log2(e) into the attention scale 1/sqrt(128).
        constexpr float t = .12751743082459868f;
        float x = full || base + g < end ? score.x * t : -1.e30f,
              y = full || base + g < end ? score.y * t : -1.e30f;
        float z = full || base + g + 8 < end ? score.z * t : -1.e30f,
              w = full || base + g + 8 < end ? score.w * t : -1.e30f;
        float ax = fmaxf(x, z), ay = fmaxf(y, w);
#pragma unroll
        for (int shift = 16; shift >= 4; shift /= 2) {
            ax = fmaxf(ax, __shfl_xor_sync(FULL, ax, shift));
            ay = fmaxf(ay, __shfl_xor_sync(FULL, ay, shift));
        }
        ax = fmaxf(mx, ax);
        ay = fmaxf(my, ay);
        float rx = exp2f(mx - ax), ry = exp2f(my - ay);
        x = full || Nodes == 1 || base < end ? exp2f(x - ax) : 0.f;
        y = full || Nodes == 1 || base < end ? exp2f(y - ay) : 0.f;
        z = full || Nodes == 1 || base < end ? exp2f(z - ax) : 0.f;
        w = full || Nodes == 1 || base < end ? exp2f(w - ay) : 0.f;
        sx = sx * rx + x + z;
        sy = sy * ry + y + w;
        mx = ax;
        my = ay;
        uint2 pv = make_uint2(transpose(pair_bits<T>(x, y), g, u),
                              transpose(pair_bits<T>(z, w), g, u));
        if (ahead)
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
#pragma unroll
        for (int d = 0; d < 8; d++) {
            int i = (lane & 7) + (lane / 16) * 8;
            auto a = readtile<true>(&tile[values][i * 16 + ((2 * d + (lane / 8) % 2) ^ (i & 7))]);
            auto &v = accum[d];
            v.x *= rx;
            v.y *= ry;
            v.z *= rx;
            v.w *= ry;
            dot<T>(v, a, pv);
        }
        __syncwarp();
        return make_int2(next, next_branch);
    };

    int base = 16 * warp, branch = 0;
    if constexpr (Prefix && Buffers == 3) {
        // After three updates the next key tile is back in slot 1.
        // The ordinary path below handles incomplete tiles and branches.
        constexpr int stride = 16 * Warps;
        if (base + 3 * stride + 16 <= n) {
            load(base, 0, vs, 0, true);
            do {
#pragma unroll
                for (int i = 0; i < 3; i++)
                    update(base + i * stride, 0, true, i);
                base += 3 * stride;
            } while (base + 3 * stride + 16 <= n);
            // Both inputs are in flight for this last complete tile.
            // The next key tile can already include a branch.
            update(base, 0, false, Primed);
            base += stride;
        }
    }
    if constexpr (Prefix) {
        // The next key tile is already in flight by the end of this
        // iteration. Both tiles must lie entirely in the shared prefix.
        for (; base + (Warps + 1) * 16 <= n; base += Warps * 16)
            update(base, 0, true);
    }
    while (base < extent) {
        int2 step = update(base, branch, false);
        base = step.x;
        branch = step.y;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int shift = 16; shift >= 4; shift /= 2) {
        sx += __shfl_xor_sync(FULL, sx, shift);
        sy += __shfl_xor_sync(FULL, sy, shift);
    }
    return make_float4(mx, my, sx, sy);
}

// Reduce the partial softmaxes in warp order. Round to the input type
// of the projection before packing for the NVFP4 multiplication.
template <int Nodes, int Threads, int Warps = W, class Stats, class Values, class T>
__device__ __forceinline__ void merge(Stats stats, Values values, T *packed, unsigned *bits,
                                      uint8_t *scales, float inv, int row, int h, int other = -1) {
    constexpr int pairs = 2 * Nodes;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int ix = threadIdx.x; ix < 128 * Nodes; ix += Threads) {
        int head = (ix % pairs) * 2, col = ix / (8 * pairs) * 16 + (ix / pairs) % 8;
        float ax = -1e30f, ay = -1e30f, sx = 0, sy = 0;
        float4 a = {};
#pragma unroll
        for (int j = 0; j < Warps; j++) {
            auto v = stats(j, ix % pairs);
            ax = fmaxf(ax, v.x);
            ay = fmaxf(ay, v.y);
        }
#pragma unroll
        for (int j = 0; j < Warps; j++) {
            auto v = stats(j, ix % pairs);
            float rx = exp2f(v.x - ax), ry = exp2f(v.y - ay);
            auto partial = values(j, ix);
            sx += v.z * rx;
            sy += v.w * ry;
            a.x += partial.x * rx;
            a.y += partial.y * ry;
            a.z += partial.z * rx;
            a.w += partial.w * ry;
        }
        auto y = packed + head * 128 + col;
        y[0] = T(a.x / sx);
        y[8] = T(a.z / sx);
        y[128] = T(a.y / sy);
        y[136] = T(a.w / sy);
    }
    // Form the out-projection input without sending the attention result
    // through global memory. One warp packs each 512-element group.
    __syncthreads();
    if (threadIdx.x < 32 * Nodes) {
        auto a = reinterpret_cast<const Block<T> *>(packed)[threadIdx.x];
        int target = other >= 0 && warp ? other : row + warp;
        encode<false>(a, bits, scales, target, h * 32 + lane, 4096, inv);
    }
}

template <int Nodes, int M, bool Ancestors, bool Prefix, bool Staged, bool Matched, int Warps,
          class T>
__device__ __forceinline__ void attention(
    const T *__restrict__ q, const T *__restrict__ key, const T *__restrict__ value, const ID *pos,
    const ID *tree, const int *path, unsigned *bits, uint8_t *scales, float inv, const char *weights) {
    constexpr bool draft = std::is_same_v<T, __nv_bfloat16>;
    // Keep a full dependency on rotation. The output projection may
    // start early but must wait for this grid before reading bits/scales.
    if constexpr (Staged)
        cudaTriggerProgrammaticLaunchCompletion();
    __shared__ uint4 tiles[Warps][2][256];
    __shared__ float4 stats[Warps][2 * Nodes];
    int row = (blockIdx.x / 8) * Nodes, h = blockIdx.x % 8, lane = threadIdx.x % 32,
        warp = threadIdx.x / 32, g = lane / 4, u = lane % 4;
    int4 pair = {};
    if constexpr (Matched) {
        pair = reinterpret_cast<const int4 *>(path)[blockIdx.x / 8];
        row = pair.x;
    }
    float4 accum[8] = {};
    auto state = stripe<Nodes, M, Ancestors, Prefix, draft, Matched, Warps>(
        q, key, value, pos, tree, path, row, h, warp, tiles[warp], accum, pair);
    if constexpr (Staged) {
        // Prefetch part of the next 8 MiB weight plane during reduction.
        // For Qwen, rotation has already requested the first MiB.
        constexpr unsigned bytes = 8192;
        constexpr unsigned start = draft ? 0 : 1 << 20;
        constexpr unsigned tiles_to_read = draft ? 512 : 384;
        static_assert(Nodes == 2 && M == 32 && Prefix && Ancestors);
        unsigned tile = blockIdx.x + 128 * threadIdx.x;
        if (tile < tiles_to_read) {
            const char *p = weights + start + tile * bytes;
            asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                         : : "l"(p), "r"(bytes), "l"(stream_policy()));
        }
    }
    constexpr int pairs = 2 * Nodes;
    if (lane < pairs)
        stats[warp][lane] = state;
    if (u < pairs) {
#pragma unroll
        for (int d = 0; d < 8; d++)
            reinterpret_cast<float4 *>(tiles[warp][0])[(d * 8 + g) * pairs + u] = accum[d];
    }
    __syncthreads();
    // The key buffers are free after wait_group 0 and the block
    // barrier. Value buffers still hold the partial accumulators.
    __shared__ __align__(16) T scratch[Ancestors ? 1 : 512 * Nodes];
    auto packed = Ancestors ? reinterpret_cast<T *>(tiles[0][1]) : scratch;
    auto moments = [&](int j, int i) { return stats[j][i]; };
    auto values = [&](int j, int i) { return reinterpret_cast<float4 *>(tiles[j][0])[i]; };
    merge<Nodes, Warps * 32, Warps>(moments, values, packed, bits, scales, inv, row, h,
                                   Matched ? pair.y : -1);
}

template <int Nodes, int M = 32, bool Ancestors = false, bool Prefix = false,
          bool Staged = false, bool Matched = false>
__global__ void attend(const half *__restrict__ q, const half *__restrict__ key,
                       const half *__restrict__ value, const ID *pos, const ID *tree,
                       const int *path, unsigned *bits, uint8_t *scales, float inv,
                       const char *weights = nullptr) {
    attention<Nodes, M, Ancestors, Prefix, Staged, Matched, W>(
        q, key, value, pos, tree, path, bits, scales, inv, weights);
}

} // namespace verifier

extern "C" int tree_pack(cudaStream_t stream, const half *q, const half *k, const half *v,
                         const int64_t *pos, const int64_t *tree, const int *path, unsigned *bits,
                         uint8_t *scales, float inv, int paired) {
    if (!(inv > 0))
        return -1;
    if (paired == 3)
        verifier::attend<2, 32, true, true>
            <<<128, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, path, bits, scales, inv);
    else if (paired == 2)
        verifier::attend<2, 32, true>
            <<<128, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, path, bits, scales, inv);
    else if (paired == 1)
        verifier::attend<2>
            <<<128, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, path, bits, scales, inv);
    else if (!paired)
        verifier::attend<1>
            <<<256, 32 * verifier::W, 0, stream>>>(q, k, v, pos, tree, path, bits, scales, inv);
    else
        return -1;
    return cudaGetLastError();
}

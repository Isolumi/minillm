// One block handles one or two nodes of one GQA group. Four warps
// split the prefix into 16-key tiles in *logical* order. A depth-d query
// reads exactly the committed prefix and d+1 entries on its branch.
// Included after the 16-value NVFP4 encoder in matrix.cu.
namespace verifier {
constexpr int W = 4;
using ID = int64_t;
constexpr unsigned FULL = ~0u;

__device__ __forceinline__ void dot(float4 &d, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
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
__device__ __forceinline__ unsigned pair_bits(float a, float b) {
    __half2_raw u = __floats2half2_rn(a, b);
    return unsigned(u.x) | (unsigned(u.y) << 16);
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

// W warps work on disjoint 16-token chunks of one causal sequence.
// K @ Q.T produces 16 rows of scores for four query heads that share a
// KV head. Use the remaining four columns for the next node when paired.
// This halves the reads of the common prefix. At the branch point each
// query still reads its own ancestors in its original reduction order.
template <int Nodes, int M, bool Ancestors, bool Prefix, bool Cache>
__device__ __forceinline__ float4 stripe(
    const half *__restrict__ q, const half *__restrict__ key, const half *__restrict__ value,
    const ID *pos, const ID *tree, const int *path, int row, int h, int warp,
    uint4 (&tile)[2][256], float4 (&accum)[8]) {
    int lane = threadIdx.x % 32, g = lane / 4, u = lane % 4;
    // A null index is the independent causal replay. Its rows form a chain.
    int n = pos[0];
    auto length = [&](int r) { return n + (path ? int(tree[M + r]) : r) + 1; };
    int first = length(row), second = Nodes == 2 ? length(row + 1) : first;
    int extent = max(first, second);
    // For an ancestor and a descendant the longer path contains both
    // prefixes. The shorter node still masks everything past its own
    // end. Topological order rules out the reverse relationship.
    bool share = false;
    if constexpr (Ancestors) {
        static_assert(Nodes == 2);
        share = !path || (first < second && path[32 * (row + 1) + first - n - 1] == row);
    }
    int query = row + (Nodes == 2 ? g / 4 : 0);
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
            const int *map = path ? path + 32 * (row + (branch | int(share))) : nullptr;
            // On a branch tile each half warp needs the same physical row.
            // Look up all 16 rows together, then broadcast two at a time.
            int slot = 0;
            if constexpr (Prefix)
                if (!full && base + 16 > n)
                    slot = physical(base + lane, n, end, map);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int j = i * 2 + lane / 16, c = lane % 16;
                int idx = base + j;
                if (!full && base + 16 > n) {
                    if constexpr (Prefix)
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

    auto update = [&](int base, int branch, bool full) {
        // With separate paths, visit the branch tile for each node
        // and update only its four MMA columns in that iteration.
        bool split = !full && Nodes == 2 && !share && base + 16 > n;
        int next_branch = split ? 1 - branch : 0;
        int next = next_branch ? base : base + W * 16;
        bool active = !split || branch == u / 2;
        int end = active ? (u < 2 ? first : second) : 0;
        load(base, 0, vs, branch, full);
        float4 score = {};
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
#pragma unroll
        for (int d = 0; d < 8; d++) {
            int i = lane % 16;
            auto k = readtile<false>(&tile[1][16 * i + ((2 * d + lane / 16) ^ (i & 7))]);
            dot(score, k, qb[d]);
        }
        __syncwarp();
        load(next, 1, ks, next_branch, full);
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
        uint2 pv = make_uint2(transpose(pair_bits(x, y), g, u), transpose(pair_bits(z, w), g, u));
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
#pragma unroll
        for (int d = 0; d < 8; d++) {
            int i = (lane & 7) + (lane / 16) * 8;
            auto a = readtile<true>(&tile[0][i * 16 + ((2 * d + (lane / 8) % 2) ^ (i & 7))]);
            auto &v = accum[d];
            v.x *= rx;
            v.y *= ry;
            v.z *= rx;
            v.w *= ry;
            dot(v, a, pv);
        }
        __syncwarp();
        return make_int2(next, next_branch);
    };

    int base = 16 * warp, branch = 0;
    if constexpr (Prefix) {
        // The next key tile is already in flight by the end of this
        // iteration. Both tiles must lie entirely in the shared prefix.
        for (; base + (W + 1) * 16 <= n; base += W * 16)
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

// Both layouts use the same order to merge four partial softmaxes and
// pack the FP16 result directly into the NVFP4 output projection input.
template <int Nodes, int Threads, class Stats, class Values>
__device__ __forceinline__ void merge(Stats stats, Values values, half *packed, unsigned *bits,
                                      uint8_t *scales, float inv, int row, int h) {
    constexpr int pairs = 2 * Nodes;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int ix = threadIdx.x; ix < 128 * Nodes; ix += Threads) {
        int head = (ix % pairs) * 2, col = ix / (8 * pairs) * 16 + (ix / pairs) % 8;
        float ax = -1e30f, ay = -1e30f, sx = 0, sy = 0;
        float4 a = {};
#pragma unroll
        for (int j = 0; j < W; j++) {
            auto v = stats(j, ix % pairs);
            ax = fmaxf(ax, v.x);
            ay = fmaxf(ay, v.y);
        }
#pragma unroll
        for (int j = 0; j < W; j++) {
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
        y[0] = half(a.x / sx);
        y[8] = half(a.z / sx);
        y[128] = half(a.y / sy);
        y[136] = half(a.w / sy);
    }
    // Form the out-projection input without sending the FP16 result
    // through global memory. One warp packs each 512-element group.
    __syncthreads();
    if (threadIdx.x < 32 * Nodes) {
        auto a = reinterpret_cast<const Block<half> *>(packed)[threadIdx.x];
        encode<false>(a, bits, scales, row + warp, h * 32 + lane, 4096, inv);
    }
}

template <int Nodes, int M = 32, bool Ancestors = false, bool Prefix = false,
          bool Staged = false>
__global__ void attend(const half *__restrict__ q, const half *__restrict__ key,
                       const half *__restrict__ value, const ID *pos, const ID *tree,
                       const int *path, unsigned *bits, uint8_t *scales, float inv,
                       const char *weights = nullptr) {
    // Keep a full dependency on rotation. The output projection may
    // start early but must wait for this grid before reading bits/scales.
    if constexpr (Staged)
        cudaTriggerProgrammaticLaunchCompletion();
    __shared__ uint4 tiles[W][2][256];
    __shared__ float4 stats[W][2 * Nodes];
    int row = (blockIdx.x / 8) * Nodes, h = blockIdx.x % 8, lane = threadIdx.x % 32,
        warp = threadIdx.x / 32, g = lane / 4, u = lane % 4;
    float4 accum[8] = {};
    auto state = stripe<Nodes, M, Ancestors, Prefix, false>(
        q, key, value, pos, tree, path, row, h, warp, tiles[warp], accum);
    if constexpr (Staged) {
        // Rotation requested the first MiB. While merging the attention tiles,
        // request another 3 MiB of the contiguous 8 MiB output weight plane.
        constexpr unsigned bytes = 8192;
        static_assert(Nodes == 2 && M == 32 && Prefix && Ancestors);
        unsigned tile = blockIdx.x + 128 * threadIdx.x;
        if (tile < 384) {
            const char *p = weights + (1 << 20) + tile * bytes;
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
    __shared__ __align__(16) half scratch[Ancestors ? 1 : 512 * Nodes];
    auto packed = Ancestors ? reinterpret_cast<half *>(tiles[0][1]) : scratch;
    auto moments = [&](int j, int i) { return stats[j][i]; };
    auto values = [&](int j, int i) { return reinterpret_cast<float4 *>(tiles[j][0])[i]; };
    merge<Nodes, W * 32>(moments, values, packed, bits, scales, inv, row, h);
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

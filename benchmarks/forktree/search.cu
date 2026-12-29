// Batch-one Qwen3-8B. All arrays are per request except the read-only count tables.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

using Key = uint64_t;
using Id = int64_t;
constexpr int V = 151936;
constexpr int B = 32; // one warp, including the root
constexpr int D = 15; // DFlash-b16 proposes 15 tokens
constexpr int H = 24;
constexpr unsigned ALL = ~0u;
constexpr int STRIDE = B * B + 1; // extra row for the unbroken top-1 path

struct alignas(16) Entry {
    Key id;
    float count, context;
};
struct Table {
    const Entry *pairs, *triples;
    const float *inverse, *prev;
};
struct Pair {
    float ratio, context;
    int seen;
};

// Only the prompt and committed tokens of THIS request enter this set.
// At most 2*1152 entries. Tag bigrams separately from trigrams.
constexpr int LOCAL = 8192;
using Word = unsigned long long;
struct History {
    Word keys[LOCAL];
    Id last[2];
};
__device__ inline Word pair_key(int a, int b) { return 1 + Key(a) * V + b; }
__device__ inline Word triple_key(int a, int b, int c) {
    return 1 + ((Key(a) + 1) * V + b) * V + c;
}

__device__ __host__ inline unsigned addr(Key k) {
    k ^= k >> 23;
    k *= 0x2127599bf4325c37ULL;
    k ^= k >> 47;
    return k >> (64 - H);
}

// Load the static count tables once, then use the same hash on the GPU.
// A zero key marks an empty bucket. Reject malformed or oversized tables.
extern "C" int fill(Entry *table, const Key *keys, const float *counts, int n, int context) {
    for (int t = 0; t < n; t++) {
        Key k = keys[t];
        unsigned i = addr(k);
        for (int step = 0;; step++) {
            if (step >= 1024)
                return 1;
            if (!table[i].id || table[i].id == k + 1)
                break;
            i = (i + 1) & ((1u << H) - 1);
        }
        table[i].id = k + 1;
        (context ? table[i].context : table[i].count) = counts[t];
    }
    return 0;
}
__device__ inline bool seen(const History *hist, Word key) {
    int i = addr(key) & (LOCAL - 1);
    while (hist->keys[i]) {
        if (hist->keys[i] == key)
            return true;
        i = (i + 1) & (LOCAL - 1);
    }
    return false;
}
__device__ inline void insert(History *hist, Word key) {
    int i = addr(key) & (LOCAL - 1);
    for (;;) {
        auto old = atomicCAS(hist->keys + i, 0ULL, key);
        if (old == 0 || old == key)
            return;
        i = (i + 1) & (LOCAL - 1);
    }
}
__global__ void seed(History *hist, const Id *prompt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (i >= 1)
        insert(hist, pair_key(prompt[i - 1], prompt[i]));
    if (i >= 2)
        insert(hist, triple_key(prompt[i - 2], prompt[i - 1], prompt[i]));
    if (i < 2)
        hist->last[i] = prompt[n - 2 + i];
}
extern "C" int remember(cudaStream_t stream, History *hist, const Id *prompt, int n) {
    if (n < 2 || n > 1152)
        return -1;
    seed<<<(n + 127) / 128, 128, 0, stream>>>(hist, prompt, n);
    return cudaGetLastError();
}
__global__ void extend(History *hist, const int *out) {
    int n = out[0], i = threadIdx.x;
    int first = hist->last[0], second = hist->last[1];
    __syncwarp();
    if (i < n) {
        int c = out[i + 1], b = i ? out[i] : second;
        int a = i >= 2 ? out[i - 1] : i ? second : first;
        insert(hist, pair_key(b, c));
        insert(hist, triple_key(a, b, c));
    }
    if (!i) {
        hist->last[0] = n > 1 ? out[n - 1] : second;
        hist->last[1] = out[n];
    }
}

__device__ inline Entry find(const Entry *table, Key k) {
    unsigned i = addr(k);
    while (true) {
        Entry e = table[i];
        if (!e.id || e.id == k + 1)
            return e;
        i = (i + 1) & ((1u << H) - 1);
    }
}

__device__ inline float sum_warp(float v) {
#pragma unroll
    for (int s = 16; s; s /= 2)
        v += __shfl_xor_sync(ALL, v, s);
    return v;
}

// Use top-1 as a known maximum. Keep the denominator over *all* tokens.
constexpr int PARTS = (V + 1023) / 1024;
__global__ void partition(const __nv_bfloat16 *logits, const __nv_bfloat16 *top, float *sums) {
    int d = blockIdx.y, i = blockIdx.x * 1024 + threadIdx.x;
    float hi = float(top[d * B]);
    float value = 0;
#pragma unroll
    for (int j = 0; j < 8; j++, i += 128)
        if (i < V)
            value += __expf(float(logits[d * V + i]) - hi);
    value = sum_warp(value);
    __shared__ float partial[4];
    if (!(threadIdx.x & 31))
        partial[threadIdx.x >> 5] = value;
    __syncthreads();
    if (!threadIdx.x)
        sums[d * PARTS + blockIdx.x] = partial[0] + partial[1] + partial[2] + partial[3];
}

__global__ void normalize(const float *sums, const __nv_bfloat16 *top, float *logq) {
    int d = blockIdx.x, lane = threadIdx.x;
    float z = 0;
    for (int i = lane; i < PARTS; i += B)
        z += sums[d * PARTS + i];
    logq[d * B + lane] = float(top[d * B + lane]) - float(top[d * B]) - __logf(sum_warp(z));
}

// Cache each bigram once. The same (b,c) is shared by all grandparents.
// Keep P(c | b) / P(c) and the pruned context count for (b,c).
__global__ void bigrams(Table table, const Id *root, const Id *ids, Pair *pairs,
                        const History *hist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int d = i / (B * B);
    if (d >= D)
        return;
    int b = d ? ids[(d - 1) * B + ((i / B) % B)] : root[0];
    int c = ids[d * B + i % B];
    Entry bc = find(table.pairs, Key(b) * V + c);
    float inv = table.inverse[c];
    float ratio = inv ? (bc.count * inv + 20.f) / (table.prev[b] + 20.f) : 1.f;
    pairs[i] = {ratio, bc.context, hist && seen(hist, pair_key(b, c))};
}

// One warp per prefix suffix. The first marginal needs no correction.
// Paths can rejoin the same suffix even after a fork, so keep both weights.
__global__ void transitions(Table table, const Id *root, const Id *ids, const float *logq,
                            const Pair *pairs, float *edges, float on, float off, float discount,
                            const History *hist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int d = 1 + i / (B * STRIDE), key = (i / B) % STRIDE, lane = threadIdx.x % B;
    if (d >= D)
        return;
    bool main = key == B * B;
    int j = main ? 0 : key / B, k = key % B;
    if (d == 1 && j)
        return;
    int a = d > 1 ? ids[(d - 2) * B + j] : root[0], b = ids[(d - 1) * B + k], c = ids[d * B + lane];
    Pair ab = pairs[((d - 1) * B + j) * B + k];
    float context = ab.context;
    Pair bc = pairs[(d * B + k) * B + lane];
    float ratio = bc.ratio;
    float inv = table.inverse[c];
    if (context && inv) {
        float n = find(table.triples, (Key(a) * V + b) * V + c).count;
        ratio = (n * inv + 60.f * ratio) / (context + 60.f);
    }
    float pmi = fminf(10.f, fmaxf(-10.f, __logf(ratio)));
    float base = logq[d * B + lane];
    // A near-certain parent is already implicit in the drafter's marginal.
    // Only discount the correction while its raw top-1 chain is unbroken.
    float weight = main ? on - discount * __expf(logq[(d - 1) * B]) : off;
    float adjusted = base + weight * pmi;
    if (bc.seen)
        adjusted += ab.seen && seen(hist, triple_key(a, b, c)) ? 2.f : 0.5f;
    // Tail is a single unchanged class. Its probability is 1 - sum(q).
    float z = sum_warp(__expf(adjusted)) + fmaxf(0.f, 1.f - sum_warp(__expf(base)));
    edges[i] = fmaxf(0.f, __logf(z) - adjusted);
}

__device__ inline float minimum(float x) {
    // Nonnegative costs have the same ordering as unsigned integers.
    return __uint_as_float(__reduce_min_sync(ALL, __float_as_uint(x)));
}
__device__ inline int first_equal(float x, float best) {
    return __ffs(__ballot_sync(ALL, x == best)) - 1;
}

// A prefix costs at least as much as its parent. Pop the cheapest remaining
// edge, then add only its own children. Lane p owns parent p's best child.
__global__ void build(const Id *root, const Id *ids, const float *logq, const float *edges,
                      Id *tree, int *parents) {
    __shared__ float frontier[B][B];
    int lane = threadIdx.x;
    int depth = 0, history = 0, parent = -1;
    unsigned mask = 1;
    bool fork = false;
    float price = 0;
    int my_depth = 0, my_history = 0, my_parent = -1, my_fork = 0;
    unsigned my_mask = 1;
    float best = CUDART_INF_F;
    int child = 0;
#pragma unroll 1
    for (int s = 0; s < B - 1; ++s) {
        float cost = CUDART_INF_F;
        if (depth < D) {
            int row = (depth - 1) * STRIDE + (fork ? history : B * B);
            cost = price + (depth ? edges[row * B + lane] : fmaxf(0.f, -logq[lane]));
        }
        frontier[s][lane] = cost;
        float first = minimum(cost);
        int rank = first_equal(cost, first);
        if (lane == s) {
            my_depth = depth;
            my_history = history;
            my_mask = mask;
            my_fork = fork;
            my_parent = parent;
            best = first;
            child = rank;
        }
        price = minimum(best);
        parent = first_equal(best, price);
        int selected = __shfl_sync(ALL, child, parent);
        depth = __shfl_sync(ALL, my_depth, parent) + 1;
        history = (__shfl_sync(ALL, my_history, parent) % B) * B + selected;
        fork = __shfl_sync(ALL, my_fork, parent) || selected;
        mask = __shfl_sync(ALL, my_mask, parent) | (1u << (s + 1));
        __syncwarp();
        float other = lane == selected ? CUDART_INF_F : frontier[parent][lane];
        if (lane == selected)
            frontier[parent][lane] = CUDART_INF_F;
        float next = minimum(other);
        int next_rank = first_equal(other, next);
        if (lane == parent) {
            best = next;
            child = next_rank;
        }
        __syncwarp();
    }
    if (lane == B - 1) {
        my_parent = parent;
        my_depth = depth;
        my_mask = mask;
        my_history = history;
    }
    tree[lane] = lane ? ids[(my_depth - 1) * B + my_history % B] : root[0];
    tree[B + lane] = my_depth;
    tree[2 * B + lane] = my_mask;
    parents[lane] = my_parent;
}

extern "C" int plan(cudaStream_t stream, const Entry *two, const Entry *three, const float *inv,
                    const float *prev, const Id *root, const Id *ids, const __nv_bfloat16 *top,
                    const __nv_bfloat16 *logits, float *sums, float *logq, Pair *pairs,
                    float *edges, Id *tree, int *parents, const History *hist, float on, float off,
                    float discount) {
    Table table{two, three, inv, prev};
    partition<<<dim3(PARTS, D), 128, 0, stream>>>(logits, top, sums);
    normalize<<<D, B, 0, stream>>>(sums, top, logq);
    bigrams<<<D * B * B / 128, 128, 0, stream>>>(table, root, ids, pairs, hist);
    transitions<<<((D - 1) * STRIDE * B + 127) / 128, 128, 0, stream>>>(
        table, root, ids, logq, pairs, edges, on, off, discount, hist);
    build<<<1, B, 0, stream>>>(root, ids, logq, edges, tree, parents);
    return cudaGetLastError();
}

// A node belongs to the committed path iff every edge back to the root
// agrees with Qwen. The last decision contributes one additional token.
__global__ void accept(const Id *tree, const int *parents, const Id *out, Id *pos, int *lengths,
                       Id *next, const int *limit, int *result, int eos0, int eos1) {
    int lane = threadIdx.x, parent = parents[lane];
    int start = pos[0], depth = tree[B + lane];
    int previous = out[parent < 0 ? 0 : parent];
    bool reject = lane && (parent < 0 || previous != tree[lane] || previous == eos0 ||
                           previous == eos1 || start + depth >= *limit);
    unsigned wrong = __ballot_sync(ALL, reject);
    bool keep = !(wrong & unsigned(tree[2 * B + lane]));
    unsigned mask = __ballot_sync(ALL, keep);
    int count = __popc(mask);
    int last = 31 - __clz(mask);
    __syncwarp();
    pos[lane] += count;
    if (!lane) {
        lengths[1] += count;
        next[0] = out[last];
        result[0] = count;
        result[B + 1] = start;
        result[B + 2] = mask;
    }
    if (keep)
        result[1 + depth] = out[lane];
}

// Each warp owns a disjoint stripe of K or V. Walk in increasing order
// so a write can never clobber a later read, even for overlapping paths.
__global__ void compact(uint4 *cache, const int *result, int span) {
    unsigned path = result[B + 2];
    if (!(path & (path + 1)))
        return;
    int column = threadIdx.x, plane = blockIdx.x;
    auto base = cache + (plane * span + result[B + 1]) * 128 + column;
    int dst = 0;
    while (path) {
        int src = __ffs(path) - 1;
        if (dst != src)
            base[dst * 128] = base[src * 128];
        path &= path - 1;
        ++dst;
    }
}

extern "C" int finish(cudaStream_t stream, const Id *tree, const int *parents, const Id *out,
                      Id *pos, int *lengths, Id *next, const int *limit, int *result, uint4 *cache,
                      History *hist, int planes, int span, int eos0, int eos1) {
    accept<<<1, B, 0, stream>>>(tree, parents, out, pos, lengths, next, limit, result, eos0, eos1);
    if (hist)
        extend<<<1, B, 0, stream>>>(hist, result);
    compact<<<planes, 128, 0, stream>>>(cache, result, span);
    return cudaGetLastError();
}

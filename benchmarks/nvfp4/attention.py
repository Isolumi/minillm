"""Draft attention with 32 query heads and 8 KV heads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(
    Q, K, V, POS, Y, D: tl.constexpr, M: tl.constexpr, T: tl.constexpr, CAUSAL: tl.constexpr
):
    # 4 independent query heads per K/V head. M rows share the same contiguous cache.
    pid = tl.program_id(0)
    g = pid % 8
    rows = tl.arange(0, M * 4)
    r = pid // 8 * M + rows // 4
    d = tl.arange(0, 128)
    x = r * 4096 + (4 * g + rows % 4) * 128
    q = tl.load(Q + x[:, None] + d[None, :], r[:, None] < D, 0)
    start = tl.load(POS).to(tl.int32)
    end = start + D
    if CAUSAL:
        end = tl.minimum(end, start + (pid // 8 + 1) * M)
    m = tl.full((M * 4,), -float("inf"), tl.float32)
    z = tl.full((M * 4,), 0.0, tl.float32)
    a = tl.full((M * 4, 128), 0.0, tl.float32)
    for b in tl.range(0, end, T):
        c = b + tl.arange(0, T)
        # Clamp the load as well as masking scores. Tail slots can contain
        # NaNs from another request and 0 * NaN would corrupt the result.
        off = tl.where(c < end, c, 0)[:, None] * 1024 + g * 128 + d[None, :]
        k = tl.load(K + off)
        v = tl.load(V + off)
        # log2(e) / sqrt(128) folds the usual scale into the base-2 softmax.
        score = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        if CAUSAL:
            score = tl.where(c[None, :] <= start + r[:, None], score, -float("inf"))
        else:
            score = tl.where(c[None, :] < end, score, -float("inf"))
        peak = tl.maximum(tl.max(score, 1), m)
        scale = tl.exp2(m - peak)
        p = tl.exp2(score - peak[:, None])
        z = z * scale + tl.sum(p, axis=1)
        a = tl.dot(p.to(tl.bfloat16), v, a * scale[:, None])
        m = peak
    tl.store(Y + x[:, None] + d[None, :], a / z[:, None], r[:, None] < D)


def draft(q, cache, pos, *, causal=False):
    """DSpark sees all 15 positions. DSpine sees only the prefix through its own row."""
    depth = q.shape[1]
    y = torch.empty_like(q)
    _decode[(triton.cdiv(depth, 2) * 8,)](
        q, cache.keys, cache.values, pos, y, depth, 2, 128, causal, num_warps=4, num_stages=1
    )
    return y

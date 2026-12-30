"""Projection epilogues and two attention layouts for the fixed Qwen3-8B experiment."""

import torch
import triton
import triton.language as tl


@triton.jit
def _epilogue(X, Qscale, Kscale, Cos, Sin, Pos, Y, K, V, RowScale):
    program = tl.program_id(0)
    row = program // 48
    h = program % 48
    c = tl.arange(0, 128)
    a = row * 6144 + h * 128
    pos = tl.load(Pos + row)
    x = tl.load(X + a + c)
    if RowScale is not None:
        x = (x * tl.load(RowScale + row)).to(tl.float16)
    if h < 40:
        z = x.to(tl.float32)
        ac, bd = tl.split(tl.reshape(z * z, (32, 2, 2)))
        p, r = tl.split(ac)
        q, s = tl.split(bd)
        inv = tl.rsqrt(tl.sum(((p + q) + r) + s, axis=0) * (1 / 128) + 1.0e-6)
        pair = c ^ 64
        w = tl.load(tl.where(h < 32, Qscale + c, Kscale + c))
        w2 = tl.load(tl.where(h < 32, Qscale + pair, Kscale + pair))
        x2 = tl.load(X + a + pair)
        if RowScale is not None:
            x2 = (x2 * tl.load(RowScale + row)).to(tl.float16)
        v1 = (z * inv).to(x.dtype) * w
        v2 = (x2.to(tl.float32) * inv).to(x.dtype) * w2
        v = v1 * tl.load(Cos + row * 128 + c) + tl.where(c < 64, -v2, v2) * tl.load(
            Sin + row * 128 + c
        )
        if h < 32:
            tl.store(Y + row * 4096 + h * 128 + c, v)
        else:
            tl.store(K + pos * 1024 + (h - 32) * 128 + c, v)
    else:
        tl.store(V + pos * 1024 + (h - 40) * 128 + c, x)


def qkv(x, sa, rot, pos, cache, *, row_scale=None):
    length = x.shape[1]
    if row_scale is not None:
        assert x.dtype in (torch.float32, torch.float16)
        assert row_scale.dtype == torch.float32 and row_scale.shape == (length, 1)
        assert row_scale.is_contiguous() and row_scale.device == x.device
    dtype = torch.float16 if row_scale is not None else x.dtype
    q = torch.empty((length, 32, 128), dtype=dtype, device=x.device)
    _epilogue[(length * 48,)](
        x,
        sa["q_norm.weight"],
        sa["k_norm.weight"],
        rot[0],
        rot[1],
        pos,
        q,
        cache.keys,
        cache.values,
        row_scale,
        enable_fp_fusion=False,
        num_warps=1,
    )
    return q.unsqueeze(0)


@triton.jit
def _norm(X, W, Y):
    r = tl.program_id(0)
    i = tl.arange(0, 4096)
    # Fused draft products can supply FP16. Preserve the BF16 rounding
    # point before accumulating the sum of squares.
    x = tl.load(X + r * 4096 + i).to(Y.dtype.element_ty)
    xf = x.to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=0) * (1 / 4096) + 1.0e-6)
    w = tl.load(W + i)
    tl.store(Y + r * 4096 + i, (xf * inv).to(x.dtype) * w)


def draft_norm(x, w, *, round_bf16=False):
    assert x.shape[-1] == 4096
    y = torch.empty_like(x, dtype=torch.bfloat16 if round_bf16 else x.dtype)
    _norm[(x.numel() // 4096,)](x, w, y, num_warps=8)
    return y


@triton.jit
def _write_pair(X, Scale, Cos, Sin, Pos, Y, SPAN: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // 40
    h = pid % 8
    layer = (pid // 8) % 5
    c = tl.arange(0, 128)
    a = row * 10240 + layer * 2048 + h * 128
    pos = tl.load(Pos + row)
    b = layer * 2 * SPAN * 1024 + pos * 1024 + h * 128
    z = tl.load(X + a + c).to(tl.bfloat16).to(tl.float32)
    ac, bd = tl.split(tl.reshape(z * z, (32, 2, 2)))
    p, r = tl.split(ac)
    q, s = tl.split(bd)
    inv = tl.rsqrt(tl.sum(((p + q) + r) + s, axis=0) * (1 / 128) + 1.0e-6)
    pair = c ^ 64
    w = tl.load(Scale + layer * 128 + c)
    w2 = tl.load(Scale + layer * 128 + pair)
    x2 = tl.load(X + a + pair).to(tl.bfloat16)
    v1 = (z * inv).to(tl.bfloat16) * w
    v2 = (x2.to(tl.float32) * inv).to(tl.bfloat16) * w2
    out = v1 * tl.load(Cos + row * 128 + c) + tl.where(c < 64, -v2, v2) * tl.load(
        Sin + row * 128 + c
    )
    tl.store(Y + b + c, out)
    tl.store(Y + b + SPAN * 1024 + c, tl.load(X + a + 1024 + c))


def write_pair(x, w, rot, pos, y):
    n = x.shape[1]
    assert x.shape == (1, n, 10240) and x.is_contiguous() and y.is_contiguous()
    assert y.shape == (10, y.shape[1], 1024) and w.shape == (5, 128)
    assert w.dtype == y.dtype == torch.bfloat16 and x.dtype in (torch.float16, torch.bfloat16)
    _write_pair[(40 * n,)](
        x, w, rot[0], rot[1], pos, y, y.shape[1], enable_fp_fusion=False, num_warps=1
    )


@triton.jit
def _per_row(X, Y, Scale, D: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, K)
    x = tl.load(X + row * D + i, i < D, other=0.0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-8) * (1.0 / 448)
    tl.store(Scale + row, s)
    tl.store(Y + row * D + i, tl.div_rn(x, s).to(tl.float8e4nv), i < D)


def per_row(x):
    n, d = x.shape
    assert x.is_contiguous()
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((n, 1), device=x.device, dtype=torch.float32)
    _per_row[(n,)](x, y, s, d, triton.next_power_of_2(d), num_warps=16 if d == 12288 else 8)
    return y, s


@triton.jit
def _fixed(X, Y, S, K: tl.constexpr):
    i = tl.program_id(0) * K + tl.arange(0, K)
    x = tl.load(X + i).to(tl.float32)
    s = tl.load(S)
    z = tl.maximum(-448.0, tl.minimum(448.0, tl.div_rn(x, s)))
    tl.store(Y + i, z.to(tl.float8e4nv))


def fixed(x, s):
    n = x.numel()
    assert n % 1024 == 0 and x.is_contiguous()
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _fixed[(n // 1024,)](x, y, s, 1024, num_warps=4)
    return y


@triton.jit
def _rms_fp8(X, Residual, Norm, Scale, Out, Sum, ADD: tl.constexpr):
    i = tl.program_id(0) * 4096 + tl.arange(0, 4096)
    row = tl.load(X + i)
    if ADD:
        row += tl.load(Residual + i)
        tl.store(Sum + i, row)
    x = row.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1 / 4096) + 1.0e-6)
    w = tl.load(Norm + tl.arange(0, 4096))
    y = (x * inv).to(tl.float16) * w
    scale = tl.load(Scale)
    z = tl.maximum(-448.0, tl.minimum(448.0, tl.div_rn(y.to(tl.float32), scale)))
    tl.store(Out + i, z.to(tl.float8e4nv))


@triton.jit
def _gate_fp8(X, Scale, Out, K: tl.constexpr):
    idx = tl.program_id(0) * K + tl.arange(0, K)
    i = idx + (idx // 12288) * 12288
    a = tl.load(X + i).to(tl.float32)
    b = tl.load(X + i + 12288)
    y = tl.div_rn(a, 1.0 + tl.exp(-a)).to(tl.float16) * b
    scale = tl.load(Scale)
    z = tl.maximum(-448.0, tl.minimum(448.0, tl.div_rn(y.to(tl.float32), scale)))
    tl.store(Out + idx, z.to(tl.float8e4nv))


def normalized(x, w, s, residual=None):
    y = torch.empty((x.shape[1], 4096), device=x.device, dtype=torch.float8_e4m3fn)
    z = x if residual is None else torch.empty_like(x)
    _rms_fp8[(x.shape[1],)](
        x, residual, w, s, y, z, residual is not None, num_warps=8, enable_fp_fusion=False
    )
    return y, z


def gate(x, s):
    y = torch.empty((x.shape[1], 12288), device=x.device, dtype=torch.float8_e4m3fn)
    _gate_fp8[(y.numel() // 1024,)](x, s, y, 1024, num_warps=4, enable_fp_fusion=False)
    return y


@triton.jit
def _partial(X, Temp, K: tl.constexpr):
    p = tl.program_id(0)
    r = tl.arange(0, K)
    x = tl.load(X + p * K + r)
    tl.store(Temp + p, tl.max(tl.abs(x), axis=0))


@triton.jit
def _scale(X, Temp, Q, Scale, N: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, M)
    v = tl.load(Temp + i, i < N, other=0.0).to(tl.float32)
    peak = tl.max(v, axis=0)
    a = tl.maximum(peak, 1.0e-8) * (1.0 / 448)
    if p == 0:
        tl.store(Scale, a)
    offsets = p * K + tl.arange(0, K)
    x = tl.load(X + offsets).to(tl.float32)
    tl.store(Q + offsets, tl.div_rn(x, a).to(tl.float8e4nv))


def quant(x):
    n = x.numel()
    b0 = 1024
    b1 = 1024
    assert n % b0 == n % b1 == 0 and x.is_contiguous()
    temp = torch.empty(n // b0, device=x.device, dtype=x.dtype)
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((), device=x.device, dtype=torch.float32)
    _partial[(n // b0,)](x, temp, b0, num_warps=4)
    _scale[(n // b1,)](
        x, temp, y, s, temp.numel(), triton.next_power_of_2(temp.numel()), b1, num_warps=4
    )
    return y, s


@triton.jit
def _dot_candidates(X, Head, IDs, Out, K: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0, 4096)
    row = pid // K
    token = tl.load(IDs + pid)
    x = tl.load(X + row * 4096 + i).to(tl.float32)
    w = tl.load(Head + token * 4096 + i).to(tl.float32)
    tl.store(Out + pid, tl.sum(x * w, axis=0))


def choose(last, approx, head):
    # Rank a 32-token shortlist using the original FP16 weights. Break ties by ID.
    ids = approx.topk(32, sorted=False).indices
    scores = torch.empty_like(ids, dtype=torch.float16)
    _dot_candidates[(32 * 32,)](last, head, ids, scores, 32, num_warps=4)
    return torch.where(scores == scores.amax(-1, keepdim=True), ids, 151936).amin(-1)


# The archived path uses masked physical slots. Kept only for the baseline.
@triton.jit
def _tree(Q, K, V, Anc, Start, Y, B: tl.constexpr, STEP: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0, B)
    d = tl.arange(0, 128)
    start = tl.load(Start)
    bits = tl.load(Anc + i).to(tl.uint32)
    q = tl.load(Q + i[:, None] * 4096 + h * 128 + d[None, :])
    m = tl.full((B,), -float("inf"), tl.float32)
    l = tl.full((B,), 0.0, tl.float32)
    result = tl.full((B, 128), 0.0, tl.float32)
    for j in tl.range(0, start + B, STEP):
        cols = j + tl.arange(0, STEP)
        off = cols[:, None] * 1024 + (h // 4) * 128 + d[None, :]
        valid = cols[:, None] < start + B
        key = tl.load(K + off, valid, other=0.0)
        val = tl.load(V + off, valid, other=0.0)
        score = tl.dot(q, tl.trans(key)) * 0.12751743082459868
        ancestor = (bits[:, None] >> ((cols[None, :] - start) & 31).to(tl.uint32)) & 1
        allow = (cols[None, :] < start) | ((cols[None, :] < start + B) & (ancestor != 0))
        score = tl.where(allow, score, -float("inf"))
        mx = tl.maximum(m, tl.max(score, axis=1))
        adj = tl.exp2(m - mx)
        probs = tl.exp2(score - mx[:, None])
        l = l * adj + tl.sum(probs, axis=1)
        result = tl.dot(probs.to(tl.float16), val, result * adj[:, None])
        m = mx
    tl.store(Y + i[:, None] * 4096 + h * 128 + d[None, :], result / l[:, None])


def attention(q, keys, values, anc, pos, b):
    out = torch.empty_like(q[0])
    _tree[(32,)](q, keys, values, anc, pos, out, b, 64, num_warps=4, num_stages=2)
    return out


# A sparse tree can put a logical KV pair on either side of a 64-token
# boundary. Gather each query's ancestors in logical order before reducing,
# so a change to the tree cannot change the verifier's reduction order.
@triton.jit
def _paths(Tree, Index):
    r = tl.program_id(0)
    slots = tl.arange(0, 32)
    bits = tl.load(Tree + 64 + r).to(tl.uint32)
    keep = ((bits >> (slots.to(tl.uint32))) & 1).to(tl.int32)
    rank = tl.cumsum(keep, axis=0) - 1
    tl.store(Index + r * 32 + rank, slots, keep == 1)


def paths(tree):
    index = torch.zeros((32, 32), device=tree.device, dtype=torch.int32)
    _paths[(32,)](tree, index, num_warps=1)
    return index


@triton.jit
def _ordered(Q, K, V, Pos, Tree, Index, Out, Scale, STEP: tl.constexpr, NH: tl.constexpr):
    r = tl.program_id(0) // 8
    h = tl.program_id(0) % 8
    start = tl.load(Pos).to(tl.int32)
    depth = tl.load(Tree + 32 + r).to(tl.int32)
    end = start + depth + 1
    d = tl.arange(0, 128)
    head = tl.arange(0, NH)
    q = tl.load(Q + (r * 32 + h * 4 + (head[:, None])) * 128 + d[None, :])
    m = tl.full((NH,), -float("inf"), tl.float32)
    l = tl.full((NH,), 0.0, tl.float32)
    acc = tl.full((NH, 128), 0.0, tl.float32)
    for j in tl.range(0, end, STEP):
        cols = j + tl.arange(0, STEP)
        alt = tl.load(Index + r * 32 + (cols - start), mask=(cols >= start) & (cols < end), other=0)
        phy = tl.where(cols >= start, start + alt, cols)
        off = phy[:, None] * 1024 + h * 128 + d[None, :]
        k = tl.load(K + off)
        v = tl.load(V + off)
        val = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        val = tl.where(cols[None, :] < end, val, -float("inf"))
        mx = tl.maximum(m, tl.max(val, axis=1))
        adj = tl.exp2(m - mx)
        prob = tl.exp2(val - mx[:, None])
        l = l * adj + tl.sum(prob, axis=1)
        acc = tl.dot(prob.to(tl.float16), v, acc * adj[:, None])
        m = mx
    # Both verifiers round attention to FP16. The block-scaled projection
    # packs groups of 16 values itself, so only FP8 uses a tensor scale here.
    values = (acc / l[:, None]).to(tl.float16)
    if Scale is None:
        result = values
    else:
        scaled = tl.div_rn(values.to(tl.float32), tl.load(Scale))
        result = tl.maximum(-448.0, tl.minimum(448.0, scaled)).to(tl.float8e4nv)
    tl.store(
        Out + (r * 32 + h * 4 + head[:, None]) * 128 + d[None, :],
        result,
        head[:, None] < 4,
    )


def ordered(q, k, v, pos, tree, idx, scale=None):
    dtype = torch.float16 if scale is None else torch.float8_e4m3fn
    out = torch.empty((32, 4096), device="cuda", dtype=dtype)
    _ordered[(256,)](q, k, v, pos, tree, idx, out, scale, 64, 4, num_warps=4, num_stages=1)
    return out

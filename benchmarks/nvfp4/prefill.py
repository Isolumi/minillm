"""FP8 prompt processing with the same projection scales and FP16 rounding as the control."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from benchmarks.forktree import kernels as K
from benchmarks.forktree.engine import BF, FP
from benchmarks.forktree.native import WIDTH
from minillm.attention import sdpa


@triton.jit
def _normalize_pack(X, W, Quantized, Scale):
    # Match the 32-lane reduction in minillm.kernels.triton.rmsnorm for
    # prompts of length >= 16. Shorter prompts use the regular RMSNorm.
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    partial = tl.full((128,), 0.0, tl.float32)
    for i in tl.static_range(32):
        x = tl.load(X + row * 4096 + i * 128 + col).to(tl.float32)
        partial += x * x
    ac, bd = tl.split(tl.reshape(partial, (32, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    inv = tl.rsqrt(tl.sum(((a + b) + c) + d, 0) * (1.0 / 4096) + 1.0e-6)
    j = tl.arange(0, 4096)
    offset = row * 4096 + j
    z = (tl.load(X + offset).to(tl.float32) * inv).to(tl.float16) * tl.load(W + j)
    value = z.to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), 0), 1.0e-8) * (1.0 / 448)
    tl.store(Quantized + offset, tl.div_rn(value, scale).to(tl.float8e4nv))
    tl.store(Scale + row, scale)


def normalized(x, weight):
    rows = x.shape[1]
    assert x.shape == (1, rows, 4096) and x.is_contiguous() and x.dtype == FP and rows >= 16
    assert weight.shape == (4096,) and weight.dtype == FP and weight.is_contiguous()
    q = torch.empty((rows, 4096), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    _normalize_pack[(rows,)](x, weight, q, scale, enable_fp_fusion=False, num_warps=4)
    return q, scale


def project(p, layer, x, weight=None):
    rows = x.size(1)
    if weight is not None and rows >= 16:
        q, scale = normalized(x, weight)
    else:
        if weight is not None:
            x = p.normalize(x, weight)
        q, scale = K.per_row(x.view(rows, -1))
    return product(p, layer, q, scale)


def product(p, layer, q, scale):
    # The consumer restores each row's scale. Skip shapes that did
    # not reproduce the original FP32 product during initialization.
    # A paired run can share descriptors with a longer-range policy.
    if p.prompt_plans is not None and len(q) <= p.prompt_last:
        planned = p.prompt_plans.project(q, layer)
        if planned is not None:
            return planned, scale
    y = torch._scaled_mm(
        q,
        layer.weight.t(),
        p.products.one,
        layer.scale,
        out_dtype=torch.float32,
        use_fast_accum=True,
    )
    return y, scale


@triton.jit
def _restore(X, Scale, Residual, Y, N: tl.constexpr, GATE: tl.constexpr, TILE: tl.constexpr):
    col = tl.program_id(0) * TILE
    row = col // N
    offset = col + tl.arange(0, TILE)
    src = offset + row * N if GATE else offset
    scale = tl.load(Scale + row)
    a = (tl.load(X + src) * scale).to(tl.float16)
    if GATE:
        up = (tl.load(X + src + N) * scale).to(tl.float16)
        z = a.to(tl.float32)
        a = tl.div_rn(z, 1.0 + libdevice.exp(-z)).to(tl.float16) * up
    if Residual is not None:
        a += tl.load(Residual + offset)
    tl.store(Y + offset, a)


def restore(y, scale, residual=None, *, gate=False):
    rows, n = y.shape
    assert n == (24576 if gate else 4096) and y.is_contiguous() and y.dtype == torch.float32
    assert scale.shape == (rows, 1) and scale.dtype == y.dtype and scale.is_contiguous()
    if gate:
        n //= 2
    if residual is not None:
        assert residual.shape == (1, rows, n) and residual.is_contiguous() and residual.dtype == FP
    out = torch.empty((1, rows, n), device=y.device, dtype=FP)
    _restore[(rows * n // 512,)](y, scale, residual, out, n, gate, 512, num_warps=2)
    return out


@triton.jit
def _gate_rows(X, S, Q, T):
    row = tl.program_id(0)
    j = tl.arange(0, 16384)
    keep = j < 12288
    base = row * 24576 + j
    factor = tl.load(S + row)
    up = (tl.load(X + base + 12288, keep, 0.0) * factor).to(tl.float16)
    gate = (tl.load(X + base, keep, 0.0) * factor).to(tl.float16).to(tl.float32)
    y = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.float16)
    value = (y * up).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), 0), 1.0e-8) * (1.0 / 448)
    tl.store(T + row, scale)
    tl.store(Q + row * 12288 + j, tl.div_rn(value, scale).to(tl.float8e4nv), keep)


def gate_rows(y, scale, warps):
    n = len(y)
    assert y.shape == (n, 24576) and y.dtype == torch.float32 and y.is_contiguous()
    assert scale.shape == (n, 1) and scale.dtype == torch.float32 and scale.is_contiguous()
    q = torch.empty((n, 12288), device=y.device, dtype=torch.float8_e4m3fn)
    s = torch.empty_like(scale)
    _gate_rows[(n,)](y, scale, q, s, num_warps=warps)
    return q, s


def first_token(p, x):
    last = p.normalize(x[:, -1], p.norm)
    if p.reduced_first:
        return p._score(last.expand(WIDTH, -1).contiguous())[0]
    return F.linear(last, p.head)[0].argmax()


def prefill(p, prompt, *, packed=None):
    n = len(prompt)
    x = F.embedding(torch.tensor([prompt], device="cuda"), p.embedding)
    pos = torch.arange(n, device="cuda")
    rot = [t[:, :n] for t in p.rot[FP]]
    hidden = []
    for i, layer in enumerate(p.layers):
        if packed is not None and i in packed:
            x = packed[i](layer, x, pos, rot)
        else:
            z, scale = project(p, layer.qkv, x, layer.before)
            q = K.qkv(z[None], layer.norms, rot, pos, layer.cache, row_scale=scale)
            y = sdpa(
                q,
                layer.cache.keys[None, :n],
                layer.cache.values[None, :n],
                causal=n > 1,
            )
            x = restore(*project(p, layer.out, y.flatten(2).contiguous()), x)
            up = project(p, layer.gate_up, x, layer.after)
            if p.prompt_gate:
                x = restore(*product(p, layer.down, *gate_rows(*up, p.prompt_gate)), x)
            else:
                gated = restore(*up, gate=True)
                x = restore(*project(p, layer.down, gated), x)
        if i in p.features:
            hidden.append(x)
    first = first_token(p, x)
    # The five draft layers share a KV allocation. Write all five in one
    # launch and leave the first ID on the GPU until the cache is ready.
    features = F.linear(torch.cat(hidden, -1).to(BF), p.fc)
    context = F.linear(K.draft_norm(features, p.hidden_norm), p.kv)
    K.write_pair(context, p.knorm, [a[:, :n] for a in p.rot[BF]], pos, p.cache[-10:].view(BF))
    p.pos.copy_(torch.arange(n, n + WIDTH, device="cuda"))
    p.lengths[1:].fill_(n + WIDTH)
    p.buf.fill_(p.mask)
    p.buf[0, :1].copy_(first[None])
    return first.item()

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
    assert n == (24576 if gate else 4096) and y.is_contiguous() and y.dtype in (torch.float32, FP)
    assert scale.shape == (rows, 1) and scale.dtype == torch.float32 and scale.is_contiguous()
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
    # 12,288 channels fit exactly in three groups. Reduce the peak across
    # all three before quantizing so the down projection keeps one row scale.
    j = tl.arange(0, 4096)
    factor = tl.load(S + row)
    values = ()
    peak = tl.full((4096,), 0.0, tl.float32)
    for i in tl.static_range(3):
        base = row * 24576 + i * 4096 + j
        up = (tl.load(X + base + 12288) * factor).to(tl.float16)
        gate = (tl.load(X + base) * factor).to(tl.float16).to(tl.float32)
        y = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.float16)
        value = (y * up).to(tl.float32)
        values += (value,)
        peak = tl.maximum(tl.abs(value), peak)
    scale = tl.maximum(tl.max(peak, 0), 1.0e-8) * (1.0 / 448)
    tl.store(T + row, scale)
    for i in tl.static_range(3):
        offset = row * 12288 + i * 4096 + j
        tl.store(Q + offset, tl.div_rn(values[i], scale).to(tl.float8e4nv))


def gate_rows(y, scale, warps):
    n = len(y)
    assert y.shape == (n, 24576) and y.dtype in (torch.float32, FP) and y.is_contiguous()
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


@triton.jit
def _restore_pack(X, Scale, Residual, Y, W, Q, S):
    row = tl.program_id(0)
    j = tl.arange(0, 4096)
    offset = row * 4096 + j
    delta = (tl.load(X + offset) * tl.load(Scale + row)).to(tl.float16)
    value = tl.load(Residual + offset) + delta
    tl.store(Y + offset, value)

    # Keep each row in registers. Split it into the same 32 stripes as
    # _normalize_pack so the FP32 additions occur in the original order.
    stripes = (tl.trans(tl.reshape(value.to(tl.float32), (32, 128))),)
    for step in tl.static_range(5):
        groups = ()
        for i in tl.static_range(1 << step):
            pair = tl.reshape(stripes[i], (128, 2, 16 >> step))
            lo, hi = tl.split(tl.trans(pair, 0, 2, 1))
            groups += (lo, hi)
        stripes = groups
    partial = tl.full((128,), 0.0, tl.float32)
    for k in tl.static_range(32):
        v = tl.reshape(stripes[k], (128,))
        partial += v * v
    ac, bd = tl.split(tl.reshape(partial, (32, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    inv = tl.rsqrt(tl.sum(((a + b) + c) + d, 0) * (1.0 / 4096) + 1.0e-6)
    z = (value.to(tl.float32) * inv).to(tl.float16) * tl.load(W + j)
    out = z.to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(out), 0), 1.0e-8) * (1.0 / 448)
    tl.store(S + row, scale)
    tl.store(Q + offset, tl.div_rn(out, scale).to(tl.float8e4nv))


def restore_pack(y, scale, residual, weight):
    """Return the updated residual and the next projection's quantized input."""
    n = len(y)
    assert y.shape == (n, 4096) and scale.shape == (n, 1) and residual.shape == (1, n, 4096)
    assert weight.shape == (4096,) and y.dtype == scale.dtype == torch.float32
    assert weight.dtype == residual.dtype == FP
    assert all(t.is_contiguous() for t in (y, scale, residual, weight))
    x = torch.empty_like(residual)
    q = torch.empty_like(y, dtype=torch.float8_e4m3fn)
    s = torch.empty_like(scale)
    _restore_pack[(n,)](y, scale, residual, x, weight, q, s, enable_fp_fusion=False, num_warps=8)
    return x, (q, s)


def prompt_attention(layer, pos, rot, z, scale, attention, *, last=False):
    """Write all prompt keys and values, then select the queries we need."""
    n = len(pos)
    q = K.qkv(z[None], layer.norms, rot, pos, layer.cache, row_scale=scale)
    if last:
        q = q[:, -1:]
    # A single final query must see the entire prefix. An upper-left
    # causal mask on a one-row matrix would hide every key after the first.
    y = attention(
        q, layer.cache.keys[None, :n], layer.cache.values[None, :n], causal=not last and n > 1
    )
    return y.flatten(2).contiguous()


def _prompt_context(p, hidden, pos, n):
    # The five draft layers share a KV allocation. Write all five in one launch.
    features = F.linear(torch.cat(hidden, -1).to(BF), p.fc)
    context = F.linear(K.draft_norm(features, p.hidden_norm), p.kv)
    K.write_pair(context, p.knorm, [a[:, :n] for a in p.rot[BF]], pos, p.cache[-10:].view(BF))


def _prompt(p, ids, *, packed=None, fuse=False, attention=None):
    attend = sdpa if attention is None else attention
    if fuse and packed is not None:
        raise ValueError("Fused prompt processing requires FP8 in all layers")
    n = ids.size(1)
    x = F.embedding(ids, p.embedding)
    pos = torch.arange(n, device="cuda")
    rot = [t[:, :n] for t in p.rot[FP]]
    hidden = []
    side = p.prompt_stream if fuse else None
    pending = None
    for i, layer in enumerate(p.layers):
        if packed is not None and i in packed:
            x = packed[i](layer, x, pos, rot)
        else:
            if pending is None:
                z, scale = project(p, layer.qkv, x, layer.before)
            else:
                z, scale = product(p, layer.qkv, *pending)
            # Only the final row feeds the LM head. Keep all rows whenever
            # the draft needs features from this layer or a later layer.
            last = fuse and i + 1 == len(p.layers) and i not in p.features
            y = prompt_attention(layer, pos, rot, z, scale, attend, last=last)
            if last:
                x = x[:, -1:]
            out = project(p, layer.out, y)
            if fuse:
                x, gate = restore_pack(*out, x, layer.after)
                up = product(p, layer.gate_up, *gate)
            else:
                x = restore(*out, x)
                up = project(p, layer.gate_up, x, layer.after)
            if p.prompt_gate:
                down = product(p, layer.down, *gate_rows(*up, p.prompt_gate))
            else:
                down = project(p, layer.down, restore(*up, gate=True))
            if fuse and i + 1 < len(p.layers):
                x, pending = restore_pack(*down, x, p.layers[i + 1].before)
            else:
                x = restore(*down, x)
        if i in p.features:
            hidden.append(x)
            if side is not None and len(hidden) == len(p.features):
                # After layer 34 the two remaining Qwen layers only need
                # their own KV planes. Keep the taps alive until the join.
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    _prompt_context(p, hidden, pos, n)
    first = first_token(p, x)
    if side is None:
        _prompt_context(p, hidden, pos, n)
    else:
        torch.cuda.current_stream().wait_stream(side)
    p.pos.copy_(torch.arange(n, n + WIDTH, device="cuda"))
    p.lengths[1:].fill_(n + WIDTH)
    p.buf.fill_(p.mask)
    p.buf[0, :1].copy_(first[None])
    return first


def _prime_graphs(by_length, stream):
    """Upload the captured graphs together and run the first one once."""
    first, _ = next(iter(by_length.values()))
    if not hasattr(first, "raw_cuda_graph_exec"):
        for graph, _ in by_length.values():
            graph.replay()
        return
    from cuda.bindings import runtime

    target = runtime.cudaStream_t(stream.cuda_stream)
    for graph, _ in by_length.values():
        handle = runtime.cudaGraphExec_t(graph.raw_cuda_graph_exec())
        (status,) = runtime.cudaGraphUpload(handle, target)
        if status != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"Failed to upload prompt graph: {status}")

    # On the 5090, even subsequent decode graphs took ~130 us longer per
    # pass until the first uploaded prompt graph ran. Warming the uncaptured
    # prompt or replaying other lengths did not recover that time.
    first.replay()


class PromptGraphs:
    """Pre-capture exact shapes. One request at a time, on the engine's existing KV cache."""

    def __init__(self, p, first, last):
        if first < 16 or first > last or not p.prompt_gate:
            raise ValueError("Expected prompt lengths >= 16 and packed gate inputs")
        self.by_length = {}
        pool = None
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.ids = torch.zeros((1, last), device="cuda", dtype=torch.long)
            # The exact-length graphs share kernels and workspace. Warm the
            # largest shape once, then capture the same operations at each size.
            _prompt(p, self.ids, fuse=True)
            stream.synchronize()
            for n in range(last, first - 1, -1):
                ids = self.ids[:, :n]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    token = _prompt(p, ids, fuse=True)
                # Only one graph runs at a time. Read its token before the next replay.
                if pool is None:
                    pool = graph.pool()
                self.by_length[n] = graph, token
            # The capture context synchronizes on entry. Queue the uploads
            # after all captures so those synchronizations do not serialize them.
            _prime_graphs(self.by_length, stream)
        stream.synchronize()

    def run(self, prompt):
        n = len(prompt)
        graph, token = self.by_length[n]
        self.ids[0, :n].copy_(
            torch.tensor(prompt, dtype=torch.long, device="cpu"), non_blocking=True
        )
        graph.replay()
        return token.item()


def prefill(p, prompt, *, packed=None, attention=None):
    graphs = p.prompt_graphs
    if (
        graphs is not None
        and packed is None
        and attention is None
        and len(prompt) in graphs.by_length
    ):
        return graphs.run(prompt)
    return _prompt(
        p, torch.tensor([prompt], device="cuda"), packed=packed, attention=attention
    ).item()

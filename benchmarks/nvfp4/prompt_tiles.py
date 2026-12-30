"""Short Qwen prompts with a single FP8 accumulator per output.

A contiguous reduction over the hidden dimension is faster on some shapes.
For others, cuBLASLt combines several partial sums. A probe at each size
keeps a change of accumulation order out of the prompt graph.
"""

import hashlib

import torch
import triton
import triton.language as tl


def columns(m, n, k):
    """Width of the measured tile on SM120, or None for the normal plan."""
    if k == 12288 and n == 4096:
        if 49 <= m <= 64:
            return 64
        if 82 <= m <= 96 or 145 <= m <= 160:
            return 128
    if k == 4096 and n == 6144 and (49 <= m <= 64 or 82 <= m <= 96):
        return 128
    if k == n == 4096 and (82 <= m <= 96 or 145 <= m <= 160):
        return 128
    return None


@triton.jit(do_not_specialize=["m"])
def _projection(
    X,
    W,
    G,
    Y,
    m,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    if GROUP:
        yid = pid % tl.cdiv(m, 32)
        xid = pid // tl.cdiv(m, 32)
    else:
        yid = pid // (N // B)
        xid = pid % (N // B)
    row = yid * 32 + tl.arange(0, 32)
    col = xid * B + tl.arange(0, B)
    # Reuse row zero for inactive lanes. The padded rows never reach the output.
    start = tl.where(row < m, row, 0)
    inner = tl.arange(0, 128)
    x = X + start[:, None] * K + inner[None, :]
    w = W + col[:, None] * K + inner[None, :]
    y = tl.full((32, B), 0.0, tl.float32)
    for _ in range(K // 128):
        a = tl.load(x)
        b = tl.load(w, eviction_policy="evict_first")
        y = tl.dot(a, tl.trans(b), y, max_num_imprecise_acc=128)
        x += 128
        w += 128
    tl.store(Y + row[:, None] * N + col[None, :], y * tl.load(G), row[:, None] < m)


def project(x, layer, width):
    m = len(x)
    n, k = layer.weight.shape
    y = torch.empty((m, n), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(m, 32) * (n // width),)
    _projection[grid](
        x,
        layer.weight,
        layer.scale,
        y,
        m,
        n,
        k,
        width,
        m > 128,
        num_warps=4,
        num_stages=4,
    )
    return y


class Tiles:
    """Probe the exact shape before capturing any graph. Do no tuning on requests."""

    def __init__(self, original, layers):
        self.original = original
        self.selected = {}
        rng = torch.Generator(device="cuda").manual_seed(5090)
        for name in ("qkv", "out", "down"):
            blocks = [getattr(layers[i], name) for i in (0, 7, 35)]
            n, k = blocks[0].weight.shape
            for m in range(16, 193):
                width = columns(m, n, k)
                if width is not None and self.matches(blocks, m, width, rng):
                    self.selected[m, n, k] = width
        self.signature = hashlib.sha256(
            repr(sorted(self.selected.items())).encode()
        ).hexdigest()

    def matches(self, blocks, m, width, rng):
        for layer, gain in zip(blocks, (50, 10, 95), strict=True):
            x = torch.randn((m, layer.weight.size(1)), generator=rng, device="cuda")
            x = x.mul_(gain).clamp_(-448, 448).to(torch.float8_e4m3fn)
            expected = torch._scaled_mm(
                x,
                layer.weight.t(),
                self.original.products.one,
                layer.scale,
                out_dtype=torch.float32,
                use_fast_accum=True,
            )
            if not torch.equal(project(x, layer, width), expected):
                return False
        return True

    def project(self, x, layer):
        width = self.selected.get((len(x), *layer.weight.shape))
        if width is None:
            return self.original.project(x, layer)
        return project(x, layer, width)

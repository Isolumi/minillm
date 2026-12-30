"""Change intermediate storage, MLP precision or final prompt work in isolation."""

import copy
import math

import torch

from benchmarks.forktree import kernels
from minillm.attention import sdpa

from .. import prefill
from ..benchmark import LAST, POLICIES
from . import prefill4


def shift(k, weight_scale):
    """Bound an E4M3 dot product before rounding its output to FP16."""
    # Inputs to the sum are bounded by 448^2. Leave a factor of two
    # below FP16 overflow and undo the shift in the per-row scale.
    if k <= 0 or weight_scale <= 0 or not math.isfinite(weight_scale):
        raise ValueError("Expected a positive dimension and finite scale")
    bound = 448 * 448 * k * weight_scale
    return float(2 ** max(0, math.ceil(math.log2(bound / 32000))))


class Half:
    """FP8 operands and the same row scales, with an FP16 output buffer."""

    def __init__(self, p, layer):
        self.one = p.products.one
        self.weight = layer.weight
        self.factor = shift(self.weight.shape[1], float(layer.scale))
        self.scale = layer.scale / self.factor

    def __call__(self, q, scale):
        y = torch._scaled_mm(
            q,
            self.weight.t(),
            self.one,
            self.scale,
            out_dtype=torch.float16,
            use_fast_accum=True,
        )
        return y, scale * self.factor

    def project(self, x, weight=None):
        if weight is None:
            return self(*kernels.per_row(x.view(x.shape[1], -1)))
        return self(*prefill.normalized(x, weight))


class HalfLayer:
    def __init__(self, p, layer, attention):
        self.warps = p.prompt_gate
        self.attend = attention
        self.qkv = Half(p, layer.qkv)
        self.out = Half(p, layer.out)
        self.gate = Half(p, layer.gate_up)
        self.down = Half(p, layer.down)

    def __call__(self, layer, x, pos, rot):
        z, scale = self.qkv.project(x, layer.before)
        y = attend(layer, pos, rot, z, scale, self.attend)
        x = prefill.restore(*self.out.project(y), x)
        up = self.gate.project(x, layer.after)
        return prefill.restore(*self.down(*prefill.gate_rows(*up, self.warps)), x)


def attend(layer, pos, rot, z, scale, attention, *, last=False):
    """Write every key and value, even if only one query consumes them now."""
    n = len(pos)
    q = kernels.qkv(z[None], layer.norms, rot, pos, layer.cache, row_scale=scale)
    if last:
        q = q[:, -1:]
    y = attention(
        q, layer.cache.keys[None, :n], layer.cache.values[None, :n], causal=not last and n > 1
    )
    return y.flatten(2).contiguous()


class Last:
    """One query sees all prompt keys. No other row feeds the output or draft."""

    def __init__(self, p):
        self.p = p

    def __call__(self, layer, x, pos, rot):
        p = self.p
        z, scale = prefill.project(p, layer.qkv, x, layer.before)
        y = attend(layer, pos, rot, z, scale, sdpa, last=True)
        x = prefill.restore(*prefill.project(p, layer.out, y), x[:, -1:])
        up = prefill.project(p, layer.gate_up, x, layer.after)
        down = prefill.product(p, layer.down, *prefill.gate_rows(*up, p.prompt_gate))
        return prefill.restore(*down, x)


class Mixed:
    """Keep the attention projections in FP8 and repack only the MLP."""

    def __init__(self, p, attention, encode, block, peaks, i):
        self.p = p
        self.attend = attention
        self.gate = prefill4.Product(encode, block.gate_up, max(peaks[f"{i}.gate_up"]))
        self.down = prefill4.Product(encode, block.down, max(peaks[f"{i}.down"]))

    def __call__(self, layer, x, pos, rot):
        z, scale = prefill.project(self.p, layer.qkv, x, layer.before)
        y = attend(layer, pos, rot, z, scale, self.attend)
        x = prefill.restore(*prefill.project(self.p, layer.out, y), x)
        return x + self.down(self.gate(x, layer.after), gate=True)


def layers(args, engine, peaks, attention):
    p = copy.copy(engine)
    cfg = POLICIES[args.policy]
    p.prompt_plans = p.plans if cfg.get("prompt_plans") else None
    p.prompt_last = cfg.get("prompt_last", LAST)
    p.prompt_gate = cfg.get("prompt_gate", 0)
    if not p.prompt_gate:
        raise ValueError("Expected a fused FP8 prompt gate")
    attention = sdpa if attention is None else attention
    packed = {}
    if args.projections == "mlp":
        encode = prefill4.packer(args.work)
        torch.cuda.synchronize()
        # Repacking all 36 MLPs needs the space used by their FP8 copies.
        for layer in p.layers:
            layer.gate_up = layer.down = None
        torch.cuda.empty_cache()
        packed = {
            i: Mixed(p, attention, encode, block, peaks, i)
            for i, block in enumerate(p.target_blocks)
        }
    elif args.projections == "fp8_half":
        packed = {i: HalfLayer(p, layer, attention) for i, layer in enumerate(p.layers)}
    if args.last_only:
        last = len(p.layers) - 1
        if max(p.depth.features) >= last:
            raise ValueError("Draft requires the full final layer")
        # Use the regular FP32 buffer for the last layer's one-row products.
        packed[last] = Last(p)
    return packed

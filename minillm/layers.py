"""Qwen3's normalization and gated feed-forward operations."""
import torch
import torch.nn.functional as F


def norm(x, scale):
    # Accumulate in FP32, then apply the learned scale in the model dtype.
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
    return y.to(x.dtype) * scale


def mlp(h, w):
    gate = F.silu(F.linear(h, w["mlp.gate_proj.weight"]))
    up = F.linear(h, w["mlp.up_proj.weight"])
    return F.linear(gate * up, w["mlp.down_proj.weight"])

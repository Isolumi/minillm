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


RMSNORM_BACKENDS = ("eager", "native", "compiled", "flashinfer", "triton")


def get_norm(name):
    """Resolve once at model construction. Optional backends load on demand."""
    if name == "eager":
        return norm
    if name == "native":
        return lambda x, w: F.rms_norm(x, (x.shape[-1],), w, eps=1e-6)
    if name == "compiled":
        return torch.compile(norm, fullgraph=True, dynamic=False)
    if name == "flashinfer":
        from flashinfer import rmsnorm

        def flash(x, w):
            return rmsnorm(x.view(-1, x.shape[-1]), w, eps=1e-6).view_as(x)

        return flash
    if name == "triton":
        from minillm.kernels.triton.rmsnorm import rmsnorm
        return rmsnorm
    raise ValueError(f"Unknown RMSNorm backend {name!r}. Choose from {RMSNORM_BACKENDS}")

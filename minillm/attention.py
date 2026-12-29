"""Grouped attention with explicit positions for the reference and SDPA for Qwen3."""
import math
from functools import lru_cache

import torch
import torch.nn.functional as F

from minillm.kv_cache import ContiguousKVCache
from minillm.layers import norm

WIDTH, HEAD, KV_HEADS = 4096, 128, 8
THETA = 1_000_000


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def project(x, weights, normalize=norm):
    def heads(name):
        y = F.linear(x, weights[f"{name}_proj.weight"])
        return y.view(1, x.size(1), -1, HEAD)

    q = normalize(heads("q"), weights["q_norm.weight"])
    k = normalize(heads("k"), weights["k_norm.weight"])
    return q, k, heads("v")


@lru_cache
def frequencies(device, head_dim, theta):
    # Transformers computes the FP32 powers on CPU before moving the table.
    i = torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu")
    return (1.0 / (theta ** (i / head_dim))).to(device)


def angles(positions, dtype, head_dim=HEAD, theta=THETA):
    phase = torch.outer(positions.float(), frequencies(positions.device, head_dim, theta))
    phase = torch.cat((phase, phase), dim=-1)[None, :, None, :]
    return phase.cos().to(dtype), phase.sin().to(dtype)


def rotate(x, rotation):
    cos, sin = rotation
    return x * cos + rotate_half(x) * sin


def sdpa(q, k, v, *, mask=None, causal=False):
    # MiniLLM uses [batch, tokens, heads, features]. SDPA wants heads first.
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, is_causal=causal, enable_gqa=True,
    )
    return y.transpose(1, 2)


def attend(q, k, v, cache):
    if q.size(0) != 1 or k.size(0) != 1 or v.size(0) != 1:
        raise ValueError("This cache supports one sequence")
    if q.size(1) != k.size(1) or q.size(1) != v.size(1):
        raise ValueError("Q, K and V must contain the same new positions")
    start = cache.length
    if start and q.size(1) != 1:
        raise ValueError("Expected one decode row after prefill")
    cache.append(k[0], v[0])
    keys, values = cache.read_prefix()
    # The single decode row can see the entire prefix including itself.
    return sdpa(q, keys, values, causal=start == 0 and q.size(1) > 1)


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
) -> torch.Tensor:
    """grouped-query attention (GQA)."""
    # q: [B, Tq, Hq, D]
    # k/v: [B, Tk, Hkv, D]

    batch, query_tokens, query_heads, head_dim = q.shape
    key_batch, key_tokens, kv_heads, key_dim = k.shape

    assert batch == key_batch
    assert head_dim == key_dim
    assert v.shape == k.shape
    assert query_heads % kv_heads == 0
    assert len(query_positions) == query_tokens
    assert len(key_positions) == key_tokens

    repeats = query_heads // kv_heads
    k = k.repeat_interleave(repeats, dim=2)
    v = v.repeat_interleave(repeats, dim=2)

    q = q.transpose(1, 2).float()  # [B, Hq, Tq, D]
    k = k.transpose(1, 2).float()  # [B, Hq, Tk, D]
    v = v.transpose(1, 2).float()  # [B, Hq, Tk, D]

    scores = (q @ k.transpose(-1, -2)) / math.sqrt(head_dim)

    blocked = key_positions[None, :] > query_positions[:, None]
    scores = scores.masked_fill(blocked[None, None, :, :], -torch.inf)

    weights = torch.softmax(scores, dim=-1)
    return (weights @ v).transpose(1, 2)  # [B, Tq, Hq, D]


def apply_rope(x, positions, theta):
    """Variable head size for the standalone kernel benchmark."""
    return rotate(x, angles(positions.to(x.device), x.dtype, x.shape[-1], theta))


def cached_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache: ContiguousKVCache,
    theta: float,
) -> torch.Tensor:
    """Experimental reference prefill and Triton decode for benchmark.py."""
    # q.shape  # [batch, new_tokens, query_heads, head_dim]
    # k.shape  # [batch, new_tokens, kv_heads,    head_dim]
    # v.shape  # [batch, new_tokens, kv_heads,    head_dim]

    if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        raise ValueError("This cache supports one sequence")
    if q.shape[1] != k.shape[1] or q.shape[1] != v.shape[1]:
        raise ValueError("Q, K, and V must contain the same new tokens")

    start = cache.length
    positions = torch.arange(start, start + q.shape[1], device=q.device)

    q = apply_rope(q, positions, theta)
    k = apply_rope(k, positions, theta)

    cache.append(k[0], v[0])
    cached_k, cached_v = cache.read_prefix()

    if q.shape[1] == 1:
        from minillm.kernels.triton.attention import triton_decode_attention
        return triton_decode_attention(q, cached_k, cached_v)

    key_positions = torch.arange(cache.length, device=q.device)
    return reference_attention(q, cached_k, cached_v, positions, key_positions)

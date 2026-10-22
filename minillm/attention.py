import math

import torch

from minillm.kv_cache import ContiguousKVCache


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    theta: float,
):
    # x: [batch, tokens, heads, head_dim]
    head_dim = x.shape[-1]
    assert head_dim % 2 == 0
    assert len(positions) == x.shape[1]

    frequencies = theta ** (
        -torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim
    )
    positions = positions.to(device=x.device, dtype=torch.float32)
    angles = torch.outer(positions.float(), frequencies)
    angles = torch.cat((angles, angles), dim=-1)

    cos = angles.cos()[None, :, None, :].to(x.dtype)
    sin = angles.sin()[None, :, None, :].to(x.dtype)
    return x * cos + rotate_half(x) * sin


def cached_reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache: ContiguousKVCache,
    theta: float,
) -> torch.Tensor:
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
    key_positions = torch.arange(cache.length, device=q.device)

    return reference_attention(
        q, cached_k, cached_v, positions, key_positions
    )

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

"""Precompute the two token-local QKV projections. RoPE and all attention stay live."""

import torch
import triton
import triton.language as tl

from benchmarks.forktree.engine import BF, FP
from benchmarks.forktree.native import WIDTH

from .matrix import _require


@torch.inference_mode()
def build(embedding, qkv, weight):
    """Use the graph's exact 32-row product and scales, including draft rounding."""
    n = embedding.size(0)
    _require(embedding, (n, 4096), (FP,))
    _require(weight, (4096,))
    if not n or n % WIDTH or (qkv.rows, qkv.n, qkv.k) != (WIDTH, 6144, 4096):
        raise ValueError("Expected whole native blocks for the first QKV projection")
    projection = qkv.streamed(parallel=True)
    if weight.dtype == FP:
        projection.compact_scales()
    table = embedding.new_empty((n, 6144), dtype=weight.dtype)
    for start in range(0, n, WIDTH):
        rows = slice(start, start + WIDTH)
        z, _ = projection.norm(embedding[None, rows].to(weight.dtype), weight)
        table[rows].copy_(z[0])
    return table


@triton.jit
def _token_qkv(I, E, M, Y, Q, N: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0)
    row = i // (10240 // TILE)
    start = (i % (10240 // TILE)) * TILE
    token = tl.load(I + row).to(tl.int32)
    valid = (token >= 0) & (token < N)
    tl.device_assert(valid, "Token outside embedding table")
    offset = start + tl.arange(0, TILE)
    if start < 4096:
        x = tl.load(E + token * 4096 + offset, mask=valid, other=0.0)
        tl.store(Y + row * 4096 + offset, x)
    else:
        z = tl.load(M + token * 6144 + offset - 4096, mask=valid, other=0.0)
        tl.store(Q + row * 6144 + offset - 4096, z)


def lookup(ids, embedding, table):
    """Read both the residual and the unrotated QKV rows for a full tree."""
    n = embedding.size(0)
    _require(ids, (1, WIDTH), (torch.long, torch.int32))
    _require(embedding, (n, 4096), (FP,))
    _require(table, (n, 6144), (FP, BF))
    x = table.new_empty((1, WIDTH, 4096))
    z = table.new_empty((1, WIDTH, 6144))
    _token_qkv[(WIDTH * 10,)](ids, embedding, table, x, z, n, 1024, num_warps=4)
    return x, z

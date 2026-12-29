"""Qwen3 FP16 RMSNorm with the FP32 reduction order of the eager CUDA reference."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm(X, W, Y, M, N: tl.constexpr, LANES: tl.constexpr,
             ROWS: tl.constexpr, BLOCK: tl.constexpr, FULL: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = row[:, None] < M
    # PyTorch reduces four adjacent FP32 values per logical lane. It accumulates
    # each component across tiles before combining the four partial sums.
    cols = tl.arange(0, LANES * 4)
    parts = tl.full((ROWS, LANES * 4), 0., tl.float32)
    for i in tl.static_range(N // (4 * LANES)):
        idx = row[:, None] * N + i * 4 * LANES + cols[None, :]
        if FULL:
            values = tl.load(X + idx).to(tl.float32)
        else:
            values = tl.load(X + idx, valid, other=0.).to(tl.float32)
        parts += values * values
    ac, bd = tl.split(tl.reshape(parts, (ROWS, LANES, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    partial = ((a + b) + c) + d

    # Fold high lanes onto low lanes before the final 32-way warp reduction.
    for j in tl.static_range(tl.constexpr(LANES.bit_length() - 6)):
        partial = tl.sum(tl.reshape(partial, (ROWS, 2, LANES // (2 ** (j + 1)))), axis=1)
    inv = tl.rsqrt(tl.sum(partial, axis=1) * (1.0 / N) + 1.e-6)
    for i in tl.static_range(N // BLOCK):
        col = i * BLOCK + tl.arange(0, BLOCK)
        idx = row[:, None] * N + col[None, :]
        if FULL:
            x = tl.load(X + idx)
        else:
            x = tl.load(X + idx, valid, other=0.)
        w = tl.load(W + col)
        # Qwen rounds the normalized vector to FP16 *before* applying the scale.
        y = (x.to(tl.float32) * inv[:, None]).to(tl.float16) * w[None, :]
        if FULL:
            tl.store(Y + idx, y)
        else:
            tl.store(Y + idx, y, valid)


def configurations(width):
    """(rows per program, output tile width, warps) for the offline sweep."""
    if width == 128:
        return [(rows, 128, warps) for rows, warps in
                [(1, 1), (2, 2), (4, 4), (8, 4), (8, 8), (16, 4), (16, 8), (32, 8)]]
    return [(1, block, warps) for block in (512, 2048, 4096) for warps in (1, 2, 4, 8, 16)]


def configuration(m, n):
    # One warp per 128-wide row. For width 4096, keep one thread per
    # logical lane so Triton will not reassociate the final reduction.
    if n == 128:
        return (8, 128, 8)
    return (1, 4096, max(1, 16 >> (m.bit_length() - 1)))


def rmsnorm(x, weight, *, config=None):
    """Run on contiguous FP16 inputs with a shared scale along the last dimension."""
    n = x.shape[-1] if x.ndim else 0
    if (n not in (128, 4096) or weight.shape != (n,) or not x.is_cuda
            or x.device != weight.device or x.dtype != torch.float16 or x.dtype != weight.dtype
            or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("Expected contiguous CUDA FP16 rows of width 128 or 4096 and matching scale")
    m = x.numel() // n
    y = torch.empty_like(x)
    if not m:
        return y
    # Match the logical lane count chosen by ATen Reduce.cuh for each row.
    lanes = 32 if n == 128 or m >= 16 else 512 >> (m.bit_length() - 1)
    if config is None:
        config = configuration(m, n)
    elif config not in configurations(n):
        raise ValueError("Unsupported RMSNorm launch configuration")
    rows, block, warps = config
    _rmsnorm[(triton.cdiv(m, rows),)](
        x, weight, y, m, n, lanes, rows, block, m % rows == 0,
        num_warps=warps, enable_fp_fusion=False,
    )
    return y

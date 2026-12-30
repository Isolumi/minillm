"""Translate SM120 MMA tiles to the row-major NVFP4 checkpoint layout."""

import torch


def row_major(bits, factors):
    if bits.ndim != 3 or bits.shape[2] != 512 or bits.dtype != torch.uint8:
        raise ValueError("Expected 16 by 64 packed NVFP4 tiles")
    r, c = bits.shape[:2]
    if factors.shape != (r, c, 64) or factors.dtype != torch.uint8:
        raise ValueError("Expected one E4M3 factor per 16 weights")
    # Within a tile the lane holds rows g and g+8, with K offsets 0 and 32.
    values = bits.view(r, c, 8, 4, 2, 2, 4).permute(0, 5, 2, 1, 4, 3, 6).reshape(r * 16, c * 32)
    scales = factors.view(r, c, 8, 2, 4).permute(0, 3, 2, 1, 4).reshape(r * 16, c * 4)
    return values, scales.view(torch.float8_e4m3fn)


def mma_tiles(values, scales):
    """Inverse of row_major, including the sign bit on both zero codes."""
    if values.ndim != 2 or values.dtype != torch.uint8:
        raise ValueError("Expected a matrix of packed E2M1 pairs")
    n, b = values.shape
    if n % 16 or b % 32 or scales.shape != (n, b // 8) or scales.dtype != torch.float8_e4m3fn:
        raise ValueError("Invalid E4M3 grouping or incomplete MMA tiles")
    r, c = n // 16, b // 32
    bits = values.view(r, 2, 8, c, 2, 4, 4).permute(0, 3, 2, 5, 4, 1, 6).reshape(r, c, 512)
    f = scales.view(torch.uint8).view(r, 2, 8, c, 4).permute(0, 3, 2, 1, 4).reshape(r, c, 64)
    return bits, f

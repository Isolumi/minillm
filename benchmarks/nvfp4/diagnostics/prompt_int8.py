"""Causal prefill on SM120. Only the QK product uses row-scaled INT8.

K and V in the decode cache stay in the model's original precision. Temporary
head-major tiles let every query head read a contiguous stripe of the prompt.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from minillm.attention import sdpa


@triton.jit
def _quantize(rows):
    # Multiplication by 127 is exact for FP16 inputs converted to FP32.
    # Dividing by a rounded step instead can flip half-integer ties.
    peak = tl.max(tl.abs(rows), 1).to(tl.float32)
    divisor = tl.where(peak > 0, peak, 1.0)
    step = peak / 127.0
    codes = libdevice.rint(tl.div_rn(rows.to(tl.float32) * 127.0, divisor[:, None]))
    return codes.to(tl.int8), step


@triton.jit
def _pack(K, V, Key, Value, Scale, n, length):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    src = i[:, None] * 1024 + head * 128 + d[None, :]
    row = head * length + i
    dest = row[:, None] * 128 + d[None, :]
    k = tl.load(K + src, i[:, None] < n, 0.0)
    v = tl.load(V + src, i[:, None] < n, 0.0)
    if Scale is None:
        tl.store(Key + dest, k)
    else:
        codes, scales = _quantize(k)
        tl.store(Key + dest, codes)
        tl.store(Scale + row, scales)
    tl.store(Value + dest, v)


@triton.jit
def _blocks(q, qs, K, V, Scale, i, peak, total, acc, d, head, length, lo, hi, MASK: tl.constexpr):
    for start in tl.range(lo, hi, 64):
        j = start + tl.arange(0, 64)
        row = head * length + j
        off = row[:, None] * 128 + d[None, :]
        k = tl.load(K + off)
        v = tl.load(V + off)
        if Scale is None:
            score = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        else:
            ks = tl.load(Scale + row)
            dot = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
            score = dot.to(tl.float32) * ks[None, :] * qs[:, None]
        if MASK:
            score = tl.where(i[:, None] >= j[None, :], score, -float("inf"))
        update = tl.maximum(peak, tl.max(score, 1))
        prob = tl.exp2(score - update[:, None])
        corr = tl.exp2(peak - update)
        total = total * corr + tl.sum(prob, 1)
        acc = tl.dot(prob.to(tl.float16), v, acc * corr[:, None])
        peak = update
    return peak, total, acc


@triton.jit
def _attention(Q, K, V, Scale, Y, n, length):
    # Start the longest rows first. Only the last two key tiles need a mask.
    pid = tl.program_id(0)
    head = pid % 32
    kv = head // 4
    start = (tl.cdiv(n, 128) - 1 - pid // 32) * 128
    i = start + tl.arange(0, 128)
    d = tl.arange(0, 128)
    off = i[:, None] * 4096 + head * 128 + d[None, :]
    rows = tl.load(Q + off, i[:, None] < n, 0.0)
    if Scale is None:
        q, qs = rows, None
    else:
        q, step = _quantize(rows)
        qs = step * 0.12751743082459868  # log2(e) / sqrt(128)
    total = tl.full((128,), 0.0, tl.float32)
    peak = tl.full((128,), -1e30, tl.float32)
    acc = tl.full((128, 128), 0.0, tl.float32)
    peak, total, acc = _blocks(
        q, qs, K, V, Scale, i, peak, total, acc, d, kv, length, 0, start, False
    )
    peak, total, acc = _blocks(
        q, qs, K, V, Scale, i, peak, total, acc, d, kv, length, start, start + 128, True
    )
    tl.store(Y + off, acc / total[:, None], i[:, None] < n)


def attend(q, k, v, *, causal, quantize=True):
    """Process a fresh prompt. No shifted causal mask and no KV append."""
    if q.ndim != 4:
        raise ValueError("Expected a batch of one Qwen prompt")
    n = q.shape[1]
    if (
        not 1 <= n <= 32768
        or q.shape != (1, n, 32, 128)
        or k.shape != (1, n, 8, 128)
        or v.shape != k.shape
        or not q.is_cuda
        or any(
            x.dtype != torch.float16 or x.device != q.device or not x.is_contiguous()
            for x in (q, k, v)
        )
        or (n > 1 and not causal)
    ):
        raise ValueError("Expected contiguous FP16 Qwen heads and full causal prefill")
    if n == 1:
        return sdpa(q, k, v, causal=False)
    length = triton.cdiv(n, 128) * 128
    key = torch.empty((8, length, 128), dtype=torch.int8 if quantize else q.dtype, device=q.device)
    value = torch.empty_like(key, dtype=q.dtype)
    scales = torch.empty((8, length), dtype=torch.float32, device=q.device) if quantize else None
    y = torch.empty_like(q)
    _pack[(length // 32, 8)](k, v, key, value, scales, n, length, num_warps=4, num_stages=1)
    _attention[(length // 128 * 32,)](
        q, key, value, scales, y, n, length, num_warps=8, num_stages=2
    )
    return y

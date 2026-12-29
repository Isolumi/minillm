import torch
import triton
import triton.language as tl


@triton.jit
def _prefill_kernel(
    Q,
    K,
    V,
    O,
    TQ: tl.constexpr,
    TK: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    """Compute causal attention for a block of query tokens over cached K/V.

    Args:
        Q: Query data pointer, shape [1, TQ, HQ, D].
        K: Cached key data pointer, shape [1, TK, HKV, D].
        V: Cached value data pointer, shape [1, TK, HKV, D].
        O: Float32 output data pointer, shape [1, TQ, HQ, D].
        TQ: Number of new query tokens in this call.
        TK: Total cached tokens, including the new tokens. Must be >= TQ.
        HQ: Number of query heads. Must be a multiple of HKV.
        HKV: Number of key/value heads.
        D: Number of elements per head.
        BQ: Number of query rows processed by one program.
        BK: Number of cached key/value tokens processed per loop iteration.
        BD: Padded head dimension, a power of two >= max(16, D).

    TQ through BD are compile-time constants.
    """
    block = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // (HQ // HKV)

    rows = block * BQ + tl.arange(0, BQ)
    d = tl.arange(0, BD)

    query_positions = TK - TQ + rows

    # new queries occupy the final TQ positions of the cached prefix


@triton.jit
def _decode_kernel(
    Q,
    K,
    V,
    O,
    T: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    """Compute attention for one query token over cached K/V.

    Args:
        Q: Query data pointer, shape [1, 1, HQ, D].
        K: Cached key data pointer, shape [1, T, HKV, D].
        V: Cached value data pointer, shape [1, T, HKV, D].
        O: Output data pointer, shape [1, 1, HQ, D].
        T: Number of cached tokens, including the current token.
        HQ: Number of query heads.
        HKV: Number of key/value heads.
        D: Number of elements per head.
        BT: Number of tokens processed per tile.
        BD: D rounded up to a power of two for padded computation.

    T through BD are compile-time constants.
    """
    head = tl.program_id(0)

    queries_per_kv_head = HQ // HKV
    kv_head = head // queries_per_kv_head

    d = tl.arange(0, BD)
    q = tl.load(
        Q + head * D + d,
        mask=d < D,
        other=0,
    ).to(tl.float32)

    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    numerator = tl.zeros((BD,), tl.float32)

    for start in range(0, T, BT):
        t = start + tl.arange(0, BT)

        offsets = t[:, None] * HKV * D + kv_head * D + d[None, :]
        valid = (t[:, None] < T) & (d[None, :] < D)

        k = tl.load(K + offsets, valid, other=0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * (D**-0.5)
        scores = tl.where(t < T, scores, -float("inf"))

        new_maximum = tl.maximum(maximum, tl.max(scores, axis=0))
        correction = tl.exp(maximum - new_maximum)
        weights = tl.exp(scores - new_maximum)

        v = tl.load(V + offsets, valid, other=0).to(tl.float32)

        numerator = numerator * correction + tl.sum(weights[:, None] * v, axis=0)
        denominator = denominator * correction + tl.sum(weights, axis=0)
        maximum = new_maximum

    tl.store(
        O + head * D + d,
        numerator / denominator,
        mask=d < D,
    )


def triton_decode_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    # q: [1, 1, Hq, D], k/v: [1, T, Hkv, D]
    # Q is the latest token. Apply RoPE to Q/K before calling

    assert q.ndim == k.ndim == v.ndim == 4
    assert q.shape[:2] == (1, 1) and k.shape[0] == 1
    assert k.shape == v.shape and q.shape[-1] == k.shape[-1]
    assert q.is_cuda and q.device == k.device == v.device
    assert q.dtype == k.dtype == v.dtype
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()

    _, length, kv_heads, head_dim = k.shape
    query_heads = q.shape[2]

    assert length > 0 and kv_heads > 0 and head_dim > 0
    assert query_heads > 0 and query_heads % kv_heads == 0

    output = torch.empty(q.shape, device=q.device, dtype=torch.float32)

    with torch.cuda.device(q.device):
        _decode_kernel[(query_heads,)](
            q,
            k,
            v,
            output,
            T=length,
            HQ=query_heads,
            HKV=kv_heads,
            D=head_dim,
            BT=64,
            BD=triton.next_power_of_2(head_dim),
            num_warps=4,
        )

    return output

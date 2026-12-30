"""Score all 151,936 output rows, then rerank a shortlist in the original FP16 basis."""

import hashlib

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file, save_file

from benchmarks.forktree.kernels import _dot_candidates
from benchmarks.forktree.native import VOCAB, WIDTH, check, pointers

from .matrix import Matrix, _require

RANK = 2560
COUNT = 32
TILED_RANK = 1536
BUCKETS, KEEP = 64, 4
STRIDE = 25117  # Coprime to 151,936. No candidate gets dropped by this permutation.


def factors(hidden, weight, rank):
    """Fit the rank-r approximation minimizing squared training logit error.

    L L.T = W.T W. The leading right singular vectors V of X L give the
    features X L V. Fold L^{-T} V into W to score the full vocabulary.
    """
    x, w = hidden.float(), weight.float()
    if rank < 1 or rank > min(w.shape) or x.shape[1] != w.shape[1]:
        raise ValueError("Invalid output projection shape")
    l = torch.linalg.cholesky(w.T @ w)
    activations = x @ l
    v = torch.linalg.eigh(activations.T @ activations)[1].flip(1)[:, :rank]
    a = l @ v
    b = torch.linalg.solve_triangular(l.T, v, upper=True)
    return a, b


def fit_output(hidden, weight, work):
    a, b = factors(hidden, weight, RANK)
    scale = 2 * (hidden.float() @ a).abs().amax()
    if not torch.isfinite(scale) or scale.item() <= 0:
        raise ValueError("Invalid output activation range")
    save_file(
        {
            "project": a.half().cpu().contiguous(),
            "dual": b.half().cpu().contiguous(),
            "amax": scale.cpu(),
        },
        work / "output.safetensors",
    )


def load_output(lib, weight, work, *, buckets=False):
    path = work / "output.safetensors"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    basis = load_file(path, device="cuda")
    for key in ("project", "dual"):
        _require(basis[key], (4096, RANK), (torch.float16,))
    if buckets:
        for key in ("project", "dual"):
            basis[key] = basis[key][:, :TILED_RANK].contiguous()
        order = torch.arange(VOCAB, device=weight.device) * STRIDE % VOCAB
        weight = weight.index_select(0, order)
    matrix = Matrix(lib, weight @ basis["dual"], WIDTH, basis["amax"].item())
    return basis["project"], matrix, digest


def top32(lib, logits):
    """Select exactly the best 32 approximate scores, breaking ties by token ID."""
    _require(logits, (WIDTH, VOCAB), (torch.float16,))
    ids = torch.empty((WIDTH, COUNT), device="cuda", dtype=torch.int32)
    tmp = torch.empty((WIDTH, triton.cdiv(VOCAB, 4096), COUNT), device="cuda", dtype=torch.int32)
    check(lib.select32(*pointers(logits, tmp, ids)))
    return ids


@triton.jit
def _winner(Score, IDs, Y, K: tl.constexpr):
    row = tl.program_id(0)
    x = row * K + tl.arange(0, K)
    z = tl.load(Score + x)
    token = tl.load(IDs + x)
    best = tl.max(z, axis=0)
    tl.store(Y + row, tl.min(tl.where(z == best, token, 151936), axis=0))


@triton.jit
def _buckets(
    X, IDs, V: tl.constexpr, N: tl.constexpr, K: tl.constexpr, T: tl.constexpr, STRIDE: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid // N
    start = pid % N * (V // N)
    c = tl.arange(0, T)
    # Positive integer order keys for finite half values. Lower bucket
    # offsets win ties. The permutation back to token IDs needs 64 bits.
    x = tl.load(X + row * V + start + c, c < V // N, 0.0)
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    bits = tl.where(bits == 32768, 0, bits)
    mag = tl.where(bits >= 32768, bits ^ 65535, bits + 32768)
    order = tl.where(c < V // N, (mag << 14) + (16383 - c), 0)
    for j in tl.static_range(K):
        i = 16383 - (tl.max(order, 0) & 16383)
        tl.store(IDs + pid * K + j, ((start.to(tl.int64) + i) * STRIDE) % V)
        order = tl.where(c == i, 0, order)


def bucket_ids(logits):
    """Keep four scores per shuffled vocabulary bucket, in original model IDs."""
    _require(logits, (len(logits), VOCAB), (torch.float16,))
    ids = torch.empty((len(logits), BUCKETS * KEEP), dtype=torch.int32, device=logits.device)
    _buckets[(len(logits) * BUCKETS,)](
        logits,
        ids,
        VOCAB,
        BUCKETS,
        KEEP,
        triton.next_power_of_2(VOCAB // BUCKETS),
        STRIDE,
        num_warps=2,
    )
    return ids


def choose(lib, last, approx, head, *, buckets=False):
    ids = bucket_ids(approx) if buckets else top32(lib, approx)
    rows, count = ids.shape
    _require(last, (rows, 4096), (torch.float16,))
    scores = torch.empty_like(ids, dtype=torch.float16)
    _dot_candidates[(rows * count,)](last, head, ids, scores, count, num_warps=4)
    y = torch.empty(rows, device="cuda", dtype=torch.long)
    _winner[(rows,)](scores, ids, y, count, num_warps=1)
    return y


def load_proposal(lib, head, mapping, work, rank):
    path = work / "draft.safetensors"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    basis = load_file(path, device="cuda")
    _require(basis["project"], (4096, 2048), (torch.bfloat16,))
    _require(basis["dual"], (4096, 2048), (torch.float16,))
    w = head.index_select(0, mapping)
    m = Matrix(lib, w @ basis["dual"][:, :rank].contiguous(), 15, basis["amax"].item())
    return basis["project"][:, :rank].contiguous(), m.streamed(), digest

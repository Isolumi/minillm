"""Shortlist all 151,936 candidates and rescore the top 32 in the original basis."""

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


def load_output(lib, weight, work):
    path = work / "output.safetensors"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    basis = load_file(path, device="cuda")
    for key in ("project", "dual"):
        _require(basis[key], (4096, RANK), (torch.float16,))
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


def choose(lib, last, approx, head):
    ids = top32(lib, approx)
    scores = torch.empty_like(ids, dtype=torch.float16)
    _dot_candidates[(WIDTH * COUNT,)](last, head, ids, scores, COUNT, num_warps=4)
    y = torch.empty(WIDTH, device="cuda", dtype=torch.long)
    _winner[(WIDTH,)](scores, ids, y, COUNT, num_warps=1)
    return y

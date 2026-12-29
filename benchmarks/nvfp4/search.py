"""Build 512 candidates per depth without sorting all 98,304 draft scores."""

import torch
import triton
import triton.language as tl

from benchmarks.forktree.kernels import _dot_candidates
from benchmarks.pctree.markov import DEPTH
from benchmarks.pctree.parallel import COMPACT, ParallelSearch, pairwise

BUCKETS, KEEP = 128, 4
SHORTLIST = BUCKETS * KEEP


def interleave(mapping):
    # Spread neighboring vocabulary IDs (e.g., groups of digits) between
    # buckets. 25,117 is coprime to 98,304, so the candidate set is unchanged.
    slots = (torch.arange(COMPACT, device=mapping.device) * 25117) % COMPACT
    return mapping.index_select(0, slots)


@triton.jit
def _shortlist(
    Logits,
    Bonus,
    Mapping,
    Values,
    IDs,
    COUNT: tl.constexpr,
    SIZE: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // COUNT
    start = pid % COUNT * SIZE
    idx = tl.arange(0, TILE)
    offset = row * COUNT * SIZE + start
    logits = tl.load(Logits + offset + idx, idx < SIZE, 0.0)
    extra = tl.load(Bonus + start + idx, idx < SIZE, 0.0)
    rank = tl.where(idx < SIZE, (logits + extra).to(tl.float32), -float("inf"))
    for j in tl.static_range(0, K):
        winner = tl.argmax(rank, 0)
        # The bonus affects only the shortlist, never the score of a tree edge.
        tl.store(IDs + pid * K + j, tl.load(Mapping + start + winner))
        tl.store(Values + pid * K + j, tl.load(Logits + offset + winner))
        rank = tl.where(idx == winner, -float("inf"), rank)


def shortlist(logits, bonus, mapping):
    assert logits.is_contiguous() and logits.shape == (DEPTH, COMPACT)
    assert logits.dtype == bonus.dtype == torch.bfloat16
    assert bonus.shape == mapping.shape == (COMPACT,)
    assert mapping.is_contiguous() and bonus.is_contiguous() and mapping.dtype == torch.long
    span = COMPACT // BUCKETS
    values = torch.empty((DEPTH, SHORTLIST), dtype=logits.dtype, device=logits.device)
    ids = torch.empty_like(values, dtype=torch.long)
    _shortlist[(BUCKETS * DEPTH,)](
        logits,
        bonus,
        mapping,
        values,
        ids,
        BUCKETS,
        span,
        KEEP,
        triton.next_power_of_2(span),
        num_warps=1,
    )
    return ids, values


class BucketSearch(ParallelSearch):
    def candidates(self, root, logits):
        root = root.view(-1)[:1]
        # A projected proposal carries the original hidden state and
        # uncompressed LM head. Restore all 512 scores before tree search.
        if isinstance(logits, tuple):
            predicted, hidden, head = logits
            ids, values = shortlist(predicted, self.bonus, self.mapping)
            _dot_candidates[(DEPTH * SHORTLIST,)](hidden, head, ids, values, SHORTLIST, num_warps=4)
        else:
            ids, values = shortlist(logits, self.bonus, self.mapping)
        return root, ids, values, pairwise(root, ids, self.weights)

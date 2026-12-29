"""Shortlist tokens, then condition every pair of adjacent rows at once."""

import ctypes as C

import torch

from benchmarks.forktree.engine import Linear
from benchmarks.forktree.native import VOCAB, WIDTH, F, I, P, Search, check, pointers

from .markov import DEPTH, RANK

SHORTLIST = 768
COMPACT = 98304


def vocabulary(left, eos, size):
    """Keep the largest Markov input vectors and both stop IDs. No prompt statistics."""
    if not SHORTLIST <= size <= len(left):
        raise ValueError("Invalid number of draft vocabulary rows")
    norm = left.float().norm(dim=1)
    norm[list(eos)] = torch.inf
    return norm.topk(size).indices.sort().values


def project(p, left, size):
    if size == VOCAB:
        return None
    mapping = vocabulary(left, p.eos, size)
    # The target continues to use the very same p.dhead, including its scale.
    head = p.dhead
    p.draft_head = Linear(head.weight.index_select(0, mapping), head.scale, None)
    return mapping


def priority(weights, mapping):
    """Cheap shortlist heuristic only. The tree uses the original, unshifted scores."""
    left, right = weights
    bonus = 0.25 * left.float().norm(dim=1) + 0.35 * right.float().norm(dim=1)
    bonus = bonus - bonus.mean()
    if mapping is not None:
        bonus = bonus.index_select(0, mapping)
    return bonus.bfloat16()


def library(path, *, name="pctree.so", shortlist=SHORTLIST):
    lib = C.CDLL(str((path / name).resolve()))
    lib.setup.argtypes = [I, I, I]
    lib.plan_tree.argtypes = [P] * 7 + [I, F]
    check(lib.setup(WIDTH, DEPTH, shortlist))
    return lib


def pairwise(root, ids, weights):
    left, right = weights
    count = ids.shape[1]
    # Row zero has a known parent. Repeat it so all 15 depths fit in one BMM.
    prev = torch.cat((root.expand(count), ids[:-1].flatten()))
    a = left.index_select(0, prev).view(DEPTH, count, RANK)
    b = right.index_select(0, ids.flatten()).view(DEPTH, count, RANK)
    return torch.bmm(a, b.transpose(1, 2))


class ParallelSearch(Search):
    def __init__(self, lib, planner, weights, mapping, *, branches, temperature):
        super().__init__(lib, None)
        self.weights = weights
        self.planner = planner
        self.mapping = mapping
        self.branches = branches
        self.temperature = temperature
        self.bonus = priority(weights, mapping)

    def candidates(self, root, logits):
        """Score edges before spending a fixed number of verifier slots."""
        assert logits.dtype == torch.bfloat16 and logits.shape == (
            DEPTH,
            VOCAB if self.mapping is None else self.mapping.numel(),
        )
        root = root.view(-1)[:1]
        ids = (logits + self.bonus).topk(SHORTLIST).indices
        values = logits.gather(1, ids)
        if self.mapping is not None:
            ids = self.mapping.index_select(0, ids.view(-1)).view(ids.shape)
        return root, ids, values, pairwise(root, ids, self.weights)

    def plan(self, root, logits, tree):
        assert tree.shape == (3, WIDTH) and root.dtype == tree.dtype == torch.int64
        root, ids, values, bias = self.candidates(root, logits)
        check(
            self.planner.plan_tree(
                *pointers(root, ids, values, bias, tree, self.parents),
                self.branches,
                self.temperature,
            )
        )

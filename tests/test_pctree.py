"""Independent scalar PCTree construction and optional CUDA planner comparisons."""

import os
from pathlib import Path

import pytest
import torch

from benchmarks.forktree.native import WIDTH
from benchmarks.pctree.markov import DEPTH, RANK, chain, full_tree
from benchmarks.pctree.parallel import (
    SHORTLIST,
    ParallelSearch,
    library,
    priority,
)


def oracle(root, logits, weights, *, k, temperature=1.0, shared=False, priority=None):
    """Build every local top-k first, then apply the global budget at the end."""
    left, right = (w.double() for w in weights)
    pool = [(0.0, 0, -1, root)]
    frontier = [0]
    greedy = root
    for d, base in enumerate(logits.double(), 1):
        current = []
        for p in frontier:
            cost, _, _, token = pool[p]
            bias = right @ left[greedy if shared else token]
            z = ((base + bias) / temperature).log_softmax(0)
            # The CUDA frontier breaks equal corrected logits by shortlist position.
            rank = torch.arange(len(z)) if priority is None else priority[d - 1]
            candidates = rank[z[rank].argsort(descending=True, stable=True)[:k]].tolist()
            if shared and p == frontier[0]:
                following = candidates[0]
            for t in candidates:
                current.append(len(pool))
                pool.append((cost - z[t].item(), d, p, t))
        if shared:
            greedy = following
        frontier = sorted(current, key=lambda j: pool[j][0])[:k]
    order = sorted(range(len(pool)), key=lambda j: pool[j][:2])[:WIDTH]
    index = {orig: i for i, orig in enumerate(order)}
    tokens, depths, masks, parents = [], [], [], []
    for i, orig in enumerate(order):
        _, depth, p, token = pool[orig]
        parent = index[p] if p >= 0 else -1
        assert parent < i
        tokens.append(token)
        depths.append(depth)
        masks.append((masks[parent] if i else 0) | (1 << i))
        parents.append(parent)
    return [tokens, depths, masks], parents


@pytest.mark.parametrize("shared", [False, True])
def test_full_tree_has_distinct_sibling_distributions(shared):
    rand = torch.Generator().manual_seed(5090)
    left, right = (torch.randn(19, 5, generator=rand) for _ in range(2))
    logits = torch.randn(DEPTH, 19, generator=rand)
    root = torch.tensor([11])
    tree, parents = full_tree(root, logits, (left, right), shared=shared)
    expected = oracle(11, logits, (left, right), k=4, shared=shared)
    assert (tree.tolist(), parents.tolist()) == expected
    assert expected != oracle(11, logits, (left, right), k=4, shared=not shared)
    assert tree[2, -1].item() & (1 << 31)


def test_anchor_predicts_the_first_draft_and_the_correction_follows_each_token():
    left = torch.eye(5)
    right = 10 * left.roll(1, 0)
    logits = torch.zeros(DEPTH, 5)
    ids = chain(torch.tensor([3]), logits, (left, right))
    assert ids.tolist() == [(i + 3) % 5 for i in range(DEPTH + 1)]


def test_zero_cost_path_stays_prefix_closed():
    logits = torch.full((DEPTH, 8), -1000.0)
    logits[:, 2] = 0
    tree, parents = full_tree(torch.tensor([7]), logits, (torch.zeros(8, 2),) * 2)
    for i in range(DEPTH + 1):
        assert tree[:, i].tolist() == [2 if i else 7, i, (1 << (i + 1)) - 1]
        assert parents[i].item() == i - 1


@pytest.mark.parametrize("k,temperature", [(4, 1.0), (31, 1.4)])
def test_cuda_frontier_reproduces_layerwise_search(k, temperature):
    work = os.getenv("MINILLM_PCTREE_WORK")
    if not work or not torch.cuda.is_available():
        pytest.skip("Build the native search and set MINILLM_PCTREE_WORK")
    rng = torch.Generator().manual_seed(912)
    # Integer dot products are exactly representable in BF16. Powers of two
    # keep fractional offsets exact in both the scalar and matmul versions.
    v = SHORTLIST + 31
    left, right = (torch.randint(-1, 2, (v, RANK), generator=rng).float() / 4 for _ in range(2))
    ids = torch.randperm(v, generator=rng)[:SHORTLIST].sort().values
    logits = (3 * torch.randn(DEPTH, SHORTLIST, generator=rng)).bfloat16()
    full = torch.full((DEPTH, v), -torch.inf)
    full[:, ids] = logits.float()
    root = min(set(range(v)) - set(ids.tolist()))
    # Use the actual input column order, including ties in uncorrected BF16 logits.
    rank = ids[
        (logits.cuda() + priority((left.cuda(), right.cuda()), ids.cuda()))
        .topk(SHORTLIST)
        .indices.cpu()
    ]
    expected = oracle(root, full, (left, right), k=k, temperature=temperature, priority=rank)
    weights = (left.bfloat16().cuda(), right.bfloat16().cuda())
    runner = ParallelSearch(
        None, library(Path(work)), weights, ids.cuda(), branches=k, temperature=temperature
    )
    tree = torch.empty((3, WIDTH), device="cuda", dtype=torch.int64)
    runner.plan(torch.tensor([root], device="cuda"), logits.cuda(), tree)
    assert (tree.tolist(), runner.parents.tolist()) == expected

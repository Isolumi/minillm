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
    vocabulary,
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
    n = SHORTLIST + 64
    v = n + 31
    left, right = (torch.randint(-1, 2, (v, RANK), generator=rng).float() / 4 for _ in range(2))
    ids = torch.randperm(v, generator=rng)[:n].sort().values
    logits = (3 * torch.randn(DEPTH, n, generator=rng)).bfloat16()
    full = torch.full((DEPTH, v), -torch.inf)
    full[:, ids] = logits.float()
    root = min(set(range(v)) - set(ids.tolist()))
    # Use the actual input column order, including ties in uncorrected BF16 logits.
    rank = ids[
        (logits.cuda() + priority((left.cuda(), right.cuda()), ids.cuda()))
        .topk(SHORTLIST)
        .indices.cpu()
    ]
    # Normalize over precisely the shortlisted children of each parent.
    keep = torch.zeros_like(full, dtype=torch.bool).scatter_(1, rank, True)
    full.masked_fill_(~keep, -torch.inf)
    expected = oracle(root, full, (left, right), k=k, temperature=temperature, priority=rank)
    weights = (left.bfloat16().cuda(), right.bfloat16().cuda())
    runner = ParallelSearch(
        None, library(Path(work)), weights, ids.cuda(), branches=k, temperature=temperature
    )
    tree = torch.empty((3, WIDTH), device="cuda", dtype=torch.int64)
    runner.plan(torch.tensor([root], device="cuda"), logits.cuda(), tree)
    assert (tree.tolist(), runner.parents.tolist()) == expected


def test_draft_vocabulary_keeps_stop_ids_and_does_not_change_target_head():
    from types import SimpleNamespace

    from benchmarks.forktree.engine import Linear
    from benchmarks.pctree.parallel import project

    n = SHORTLIST + 23
    left = torch.arange(n).float()[:, None]
    eos = (0, 3)
    selected = vocabulary(left, eos, SHORTLIST)
    assert selected.tolist() == [0, 3, *range(25, n)]
    with pytest.raises(ValueError):
        vocabulary(left, eos, SHORTLIST - 1)
    head = Linear(left.clone(), torch.ones(()), torch.tensor(0.5))
    p = SimpleNamespace(dhead=head, eos=eos)
    assert torch.equal(project(p, left, SHORTLIST), selected)
    assert p.dhead is head and torch.equal(p.dhead.weight, left)
    assert p.draft_head is not head and torch.equal(p.draft_head.weight, left[selected])


def test_audit_always_uses_the_original_prefix_and_excludes_copy_and_bonus_tokens():
    from benchmarks.pctree.diagnostics.prefixes import analyze

    output = [1, 2, 3, 4, 5, 6, 7]
    meta = {"block_lengths": [2, 2, 2], "lookup_rounds": [False, True, False]}
    before = [([1, 2, 8], [-1, 0, 1]), ([], []), ([5, 6, 7], [-1, 0, 1])]
    after = [([1, 2, 3, 4], [-1, 0, 1, 2]), ([], []), ([5, 8], [-1, 0])]
    a = analyze(output, meta, before, after)
    assert a["passes"] == 2 and a["excluded_copies"] == 1
    assert a["longer"] == a["shorter"] == 1
    assert a["control_accepted"] == 2 and a["candidate_accepted"] == 3


def test_replay_validation_checks_stops_and_legacy_pass_boundaries():
    from copy import deepcopy

    from benchmarks.forktree.report import signature
    from benchmarks.pctree.report import validate

    row = {
        "index": 0,
        "output_ids": [3, 2],
        "terminal_id": 9,
        "block_lengths": [1, 1],
        "lookup_rounds": [False, False],
    }
    control = {"x": {"input_sha": "example", "reply_and_path_sha": signature([row])}}
    sample = deepcopy(row)
    sample.update(block_lengths=[2], lookup_rounds=[False])
    data = {"rows": {"hybrid": [row], "compact": [sample]}, "input_sha": "example"}
    run = {"policies": {"hybrid": {}, "compact": {}}, "groups": {"x": data}}
    assert validate([run], control) == {"x": 1}
    sample["terminal_id"] = 8
    with pytest.raises(ValueError, match="Changed output"):
        validate([run], control)
    sample["terminal_id"] = 9
    data["rows"]["hybrid"] = [sample]
    with pytest.raises(ValueError, match="control changed"):
        validate([run], control)


@pytest.mark.parametrize("k", [4, 31])
def test_equal_cost_siblings_have_deterministic_creation_order(k):
    work = os.getenv("MINILLM_PCTREE_WORK")
    if not work or not torch.cuda.is_available():
        pytest.skip("Build the native search and set MINILLM_PCTREE_WORK")
    # Each candidate has the same score. Ties use the input shortlist order,
    # then breadth-first parent order. Check the shallower 31-sibling case too.
    n = SHORTLIST
    tree = torch.empty((3, WIDTH), dtype=torch.int64, device="cuda")
    scores = torch.zeros((DEPTH, n), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(n, device="cuda").expand(DEPTH, n).contiguous()
    bias = torch.zeros((DEPTH, n, n), device="cuda", dtype=scores.dtype)
    parents = torch.empty(WIDTH, device="cuda", dtype=torch.int32)
    root = torch.tensor([17], device="cuda")
    from benchmarks.forktree.native import check, pointers

    check(library(Path(work)).plan_tree(*pointers(root, ids, scores, bias, tree, parents), k, 1.0))
    weights = (torch.zeros(n, 1),) * 2
    expected = oracle(17, scores.cpu(), weights, k=k)
    assert (tree.tolist(), parents.tolist()) == expected


@pytest.mark.parametrize("stop,expected", [(None, (2, 1)), (9, (3, 2))])
def test_vocabulary_probe_counts_only_eligible_positions_and_requires_exact_stops(stop, expected):
    from benchmarks.pctree.diagnostics.languages import measure

    row = {
        "output_ids": [6, 1, 2, 3],
        "terminal_id": stop,
        "block_lengths": [3 + int(stop is not None)],
    }
    result = measure({"hybrid": row, "compact": row}, {1})
    assert (result["interior_tokens"], result["outside_projection"]) == expected
    with pytest.raises(ValueError, match="verified reply"):
        measure({"hybrid": row, "compact": {**row, "terminal_id": 11}}, {1})


def test_headroom_follows_the_new_pass_boundaries_and_excludes_the_bonus():
    from benchmarks.pctree.diagnostics.headroom import replay

    # At width 32 only slot 31 fits. We use the next target decision and
    # jump to offset two, which has a request-only copy opportunity.
    trace = [([31, 32, 88], 0), ([], 0), ([], 3), ([5], 0), ([], 0)]
    assert replay(trace, 32) == 2
    assert replay(trace, 64) == 2
    assert replay(trace, 96) == 2
    assert replay(trace, 16) == 3
    assert replay([([], 0)], 32) == 1
    assert replay([], 32) == 0

"""The runner's controls need no weights. Opt in to native tests with MINILLM_FORK_WORK."""

import heapq
import math
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.forktree.data import grade
from benchmarks.forktree.native import VOCAB, mapped_counts, remap
from benchmarks.forktree.report import measures, rates, signature, summarize


def test_token_mapping_uses_bpe_pieces_and_rejects_partial_matches():
    trans = remap({"ĠNBA": 4, "NBA": 1, "!": 3}, {"NBA": 4, "ĠNBA": 2, "!": 0, "other": 3}, 5)
    assert trans.tolist() == [3, -1, 4, -1, 1]
    for order, keys, expected in [
        (2, [2 * 5 + 4, 2 * 5 + 3], 4 * VOCAB + 1),
        (3, [2 * 25 + 4 * 5, 2 * 25 + 3 * 5], (4 * VOCAB + 1) * VOCAB + 3),
    ]:
        ids, keep = mapped_counts(np.array(keys), trans, order)
        assert keep.tolist() == [True, False]
        assert ids.tolist() == [expected]


def test_accepted_edges_exclude_first_and_bonus_tokens():
    # Five visible tokens, one EOS, two rounds after prefill.
    example = {
        "output_ids": [1, 2, 3, 4, 5],
        "terminal_id": 6,
        "total_ms": 22,
        "ttft_ms": 2,
        "block_lengths": [1, 4],
        "lookup_rounds": [False, True],
    }
    result = rates(measures(example))
    assert result["pass_ms"] == 10
    assert result["decisions_per_pass"] == 2.5
    assert result["draft_tokens_per_pass"] == 1.5
    assert result["advances_pct"] == 50
    assert result["tokens_s"] == pytest.approx(5000 / 22)
    assert grade({"expected": "1234"}, "answer\n#### 1,234.0")
    assert not grade({"expected": "1234"}, "1234 is correct")


def test_comparison_repeats_preserve_denominators_and_control_paths():
    def launch(steps, t):
        return [
            {
                "index": 7,
                "output_ids": [1, 2, 3, 4],
                "terminal_id": 10,
                "total_ms": t + 1,
                "ttft_ms": 1,
                "block_lengths": steps,
                "lookup_rounds": [False] * len(steps),
            }
        ]

    control = [launch([1] * 4, t) for t in (8, 12)]
    branch = [launch([2, 2], t) for t in (4, 6)]
    assert signature(control[0]) == signature(control[1]) != signature(branch[0])
    a = summarize({"ordered": {"g": control}, "fork": {"g": branch}}, ["g"])
    assert a["fork"]["mean"]["passes"] == 2
    assert a["ordered"]["mean"]["pass_ms"] == a["fork"]["mean"]["pass_ms"] == 2.5
    assert a["fork"]["mean"]["tokens_s"] == pytest.approx(4000 / 6)
    assert a["fork"]["vs"]["ordered"]["paired_95"]["pass_time_delta_ms"] == [0, 0]


def test_marginal_control_uses_prefixes_only():
    from benchmarks.forktree.engine import lookup, prior_tree, prompt_index

    rng = random.Random(8)
    rows = [sorted([(-rng.random(), i) for i in range(32)], reverse=True) for _ in range(15)]
    (tokens, depth, masks), children = prior_tree(42, rows)
    queue = [(0, -1, 42, 0)]
    for i in range(32):
        cost, p, t, d = heapq.heappop(queue)
        assert children[p, t] == i
        assert tokens[i] == t and depth[i] == d
        assert masks[i] == (1 << i) | (0 if p < 0 else masks[p])
        if d < len(rows):
            for prob, n in rows[d]:
                heapq.heappush(queue, (cost - prob, i, n, d + 1))
    prompt = list(range(50))
    assert lookup(prompt_index(prompt), prompt, prompt[:8]) == prompt[8:39]
    assert lookup(prompt_index(prompt), prompt, prompt[:7]) == []


def test_attribution_splits_first_disagreement_from_later_matches():
    from benchmarks.forktree.diagnostics.branches import attribute

    # The second tree keeps 3 and then 4 after DFlash predicted 9 instead of 3.
    # Both trees must use the first tree's next root even when their matches differ.
    stats = attribute(
        [1, 2, 3, 4, 5, 6],
        {"block_lengths": [2, 2, 1], "lookup_rounds": [False, False, True]},
        [
            ([2, 9, 4], [1, 2], [-1, 0], [1, 2, 3, 4], [-1, 0, 1, 2]),
            ([6], [3, 4], [-1, 0], [3, 6], [-1, 0]),
        ],
    )
    assert stats["excluded_copy_passes"] == 1
    assert stats["more"] == stats["fewer"] == 1
    assert stats["tail_at"] == stats["fork_at"] == 1
    assert stats["tail_before"] == stats["fork_before"] == 1
    assert stats["tail_after"] == 0 and stats["fork_after"] == 1


@pytest.fixture(scope="module")
def search():
    from benchmarks.forktree.native import Search, counts, library
    from minillm.tokenizer import DEFAULT_MODEL

    work = os.getenv("MINILLM_FORK_WORK")
    if not work or not torch.cuda.is_available():
        pytest.skip("Provide built artifacts and pinned counts with MINILLM_FORK_WORK")
    lib = library(Path(work) / "forktree.so")
    return Search(lib, counts(lib, Path(work), DEFAULT_MODEL), local=True)


def test_whole_prefix_scores_and_history_reset(search):
    # Compute every path score on CPU using statistics read independently of
    # the GPU hash tables. Include significant mass outside the 32 candidates.
    import json

    from benchmarks.forktree.native import WIDTH, Search
    from minillm.tokenizer import DEFAULT_MODEL

    work = Path(os.environ["MINILLM_FORK_WORK"])

    def vocab(path):
        return json.loads((path / "tokenizer.json").read_bytes())["model"]["vocab"]

    q, q35 = vocab(DEFAULT_MODEL), vocab(work / "q35")
    pieces = [
        "The",
        "Ġthe",
        "Ġis",
        "Ġa",
        "Ġor",
        "Ġand",
        "Ġin",
        "Ġto",
        "Ġon",
        "Ġof",
        "Ġfor",
        "Ġit",
        "Ġbe",
        "Ġwith",
        "Ġthat",
        "ĠI",
        "Ġat",
        "Ġyou",
        "Ġcan",
        "Ġwill",
        "Ġhave",
        "Ġnot",
        "Ġthis",
        "Ġyour",
        "Ġwe",
        "Ġas",
        "Ġfrom",
        "Ġare",
        "Ġwhich",
        "Ġan",
        "Ġwas",
        ".",
    ]
    mapping = {q[k]: q35[k] for k in pieces}
    root = torch.tensor([q["The"]], device="cuda")
    logits = torch.full((15, VOCAB), -9.0, device="cuda", dtype=torch.bfloat16)
    rng = random.Random(16)
    for d in range(15):
        ids = rng.sample(list(mapping), WIDTH)
        logits[d, ids] = torch.linspace(4, -4, WIDTH, device="cuda", dtype=logits.dtype)
    tree = torch.empty((3, 32), dtype=torch.long, device="cuda")
    search.reset([17], int(root.item()), 100)
    search.plan(root, logits, tree)
    original = tree.clone()
    probs, ids = logits.float().log_softmax(-1).topk(32)
    torch.testing.assert_close(search.logq, probs, atol=2e-5, rtol=2e-6)
    with np.load(work / "ngram_counts.npz", allow_pickle=False) as data:
        raw = dict(data.items())

    def count(ks, vs, key):
        j = np.searchsorted(raw[ks], key)
        return float(raw[vs][j]) if j < len(raw[ks]) and raw[ks][j] == key else 0.0

    size = int(raw["V"])
    ids = ids.cpu().numpy()
    scores = probs.cpu().numpy().astype(float)
    edges = search.edges.cpu().numpy()
    adaptive = Search(search.lib, search.tables, on=0.41, off=0.35, discount=0.30)
    adaptive.plan(root, logits, torch.empty_like(tree))
    adaptive_edges = adaptive.edges.cpu().numpy()
    for d, j, k, main in [
        (1, 0, 0, True),
        (1, 0, 1, False),
        (5, 1, 3, False),
        (7, 0, 0, False),
        (10, 0, 0, True),
    ]:
        a = mapping[ids[d - 2, j]] if d > 1 else q35["The"]
        b = mapping[ids[d - 1, k]]
        ctx = count("keys3c", "n3c", a * size + b)
        evidence = []
        for col, cid in enumerate(ids[d]):
            c = mapping[cid]
            unigram = (float(raw["nxt"][c]) + 1.0) / (int(raw["N"]) + size)
            pair = (count("keys", "cab", b * size + c) + 20 * unigram) / (
                float(raw["prev"][b]) + 20
            )
            tri = (count("keys3", "c3", (a * size + b) * size + c) + 60 * pair) / (ctx + 60)
            pmi = max(-10, min(10, math.log(tri / unigram)))
            evidence.append(pmi)
        for actual, amount in [
            (edges, 0.2 if main else 0.45),
            (adaptive_edges, 0.41 - 0.30 * math.exp(scores[d - 1, 0]) if main else 0.35),
        ]:
            adjusted = scores[d] + amount * np.asarray(evidence)
            expected = math.log(1 - np.exp(scores[d]).sum() + np.exp(adjusted).sum()) - adjusted
            np.testing.assert_allclose(
                actual[d - 1, 1024 if main else j * 32 + k], expected, atol=3e-5, rtol=3e-5
            )
    # Full best-first search over the same edge array independently checks
    # the warp's choice of parents, including forks that rejoin the spine.
    queue = [(0.0, -1, 0)]
    nodes = []
    for slot in range(32):
        cost, parent, rank = heapq.heappop(queue)
        if slot == 0:
            tok, depth, mask, fork, prev = int(root.item()), 0, 1, False, 0
        else:
            _, pd, pm, pf, prev = nodes[parent]
            tok, depth, mask, fork = int(ids[pd, rank]), pd + 1, pm | (1 << slot), pf or rank > 0
        assert [tok, depth, mask] == tree[:, slot].tolist()
        assert int(search.parents[slot]) == parent
        nodes.append((tok, depth, mask, fork, rank))
        if depth < 15:
            row = (
                -search.logq[0].cpu().numpy()
                if not depth
                else edges[depth - 1, prev * 32 + rank if fork else 1024]
            )
            for r, v in enumerate(row):
                heapq.heappush(queue, (float(np.float32(cost) + v), slot, r))
    search.reset([q["The"], int(ids[0, 1]), int(ids[1, 5])], int(root.item()), 100)
    search.plan(root, logits, tree)
    assert search.edges[0, 1, 5].item() < edges[0, 1, 5]
    search.reset([17], int(root.item()), 100)
    search.plan(root, logits, tree)
    assert torch.equal(tree, original)


@pytest.mark.parametrize(
    "limit,eos_at", [(1, None), (2, None), (4, None), (5, 1), (6, 3), (100, None)]
)
def test_commit_path_and_cache_compaction(search, limit, eos_at):
    # Non-consecutive accepted rows, including the high bit.
    from benchmarks.forktree.native import CONTEXT

    span = CONTEXT + 32
    start = CONTEXT - limit - 1
    slots = [0, 2, 5, 17, 31]
    pos = torch.arange(start, start + 32, device="cuda")
    lengths = torch.tensor([0, start + 32], dtype=torch.int32, device="cuda")
    cache = torch.empty((82, span, 1024), dtype=torch.int16, device="cuda")
    region = cache[:, start : start + 32]
    region.random_(-30000, 30000)
    before = region.clone()
    tree = torch.zeros((3, 32), device="cuda", dtype=torch.long)
    choices = torch.arange(100, 132, device="cuda")
    root = torch.tensor([99], device="cuda")
    search.reset(list(range(start)), 99, limit + 1)
    search.parents.fill_(-1)
    for d, j in enumerate(slots):
        tree[0, j] = 99 if not d else 100 + slots[d - 1]
        tree[1, j] = d
        tree[2, j] = sum(1 << i for i in slots[: d + 1])
        if d:
            search.parents[j] = slots[d - 1]
    # The real builder supplies a mask with at least the node's own bit.
    for j in set(range(32)) - set(slots):
        tree[2, j] = (1 << j) | 1
    if eos_at is not None:
        choices[slots[eos_at]] = 151645
    search.commit(tree, choices, pos, lengths, root, cache, (151643, 151645))
    n = min(len(slots), limit, (eos_at + 1 if eos_at is not None else 32))
    assert search.result[: 1 + n].tolist() == [n, *choices[slots[:n]].tolist()]
    assert root.item() == int(choices[slots[n - 1]])
    assert torch.equal(region[:, :n], before[:, slots[:n]])
    assert torch.equal(region[:, n:], before[:, n:])
    assert lengths.tolist() == [0, start + 32 + n] and pos[0].item() == start + n


@pytest.mark.parametrize("count", [1, 7, 31])
def test_copy_path_stops_at_last_real_guess(search, count):
    from benchmarks.forktree.native import CONTEXT

    # Predictions match even the padded suffix. The last real guess may be at
    # slot 31, where all 32 path bits are set and the cache needs no movement.
    cache = torch.empty((82, CONTEXT + 32, 1024), dtype=torch.int16, device="cuda")
    pos = torch.arange(4, 36, device="cuda")
    lengths = torch.tensor([0, 36], dtype=torch.int32, device="cuda")
    tree = torch.tensor(
        [list(range(10, 42)), list(range(32)), [(2 << i) - 1 for i in range(32)]], device="cuda"
    )
    root = tree[0, :1].clone()
    choices = tree[0] + 1
    search.reset([7, 8, 9, 10], 10, 64)
    search.linear(count)
    search.commit(tree, choices, pos, lengths, root, cache, (151643, 151645))
    assert search.result[: count + 2].tolist() == [count + 1, *range(11, 12 + count)]
    assert search.history[-2:].tolist() == [10 + count, 11 + count]
    assert root.item() == 11 + count and pos[0].item() == 5 + count


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_attention_is_independent_of_physical_slots():
    from benchmarks.forktree import kernels as ops

    torch.manual_seed(5090)
    q = torch.randn((1, 32, 32, 128), device="cuda", dtype=torch.float16)
    key, value = [torch.randn(128, 8, 128, device="cuda", dtype=q.dtype) for _ in range(2)]
    tree = torch.zeros(3, 32, device="cuda", dtype=torch.long)
    tree[2, 0] = 1
    for j in range(1, 32):
        p = (j - 1) // 2
        tree[1, j] = tree[1, p] + 1
        tree[2, j] = tree[2, p] | (1 << j)
    # Keep parents first but reverse the order of siblings.
    perm = [0, *[i for j in range(1, 31, 2) for i in (j + 1, j)], 31]
    alt = tree[:, perm].contiguous()
    masks = tree[2].tolist()
    alt[2] = torch.tensor(
        [sum(((masks[j] >> k) & 1) << i for i, k in enumerate(perm)) for j in perm], device="cuda"
    )
    scale = torch.tensor(0.003, device="cuda")
    for n in [1, 35, 61, 63, 64, 65, 90]:
        pos = torch.arange(n, n + 32, device="cuda")
        ref = ops.ordered(q, key, value, pos, tree, ops.paths(tree), scale)
        k, v = key.clone(), value.clone()
        k[pos], v[pos] = key[pos[perm]], value[pos[perm]]
        got = ops.ordered(q[:, perm].contiguous(), k, v, pos, alt, ops.paths(alt), scale)
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8)[perm])

    # Zero queries give every visible position exactly the same weight.
    # Compare against a directly indexed mean across a tile boundary.
    n = 62
    pos = torch.arange(n, n + 32, device="cuda")
    value.random_(-50, 50)
    result = ops.ordered(q.zero_(), key, value, pos, tree, ops.paths(tree), scale.fill_(1))
    for row in (0, 1, 2, 9, 19, 31):
        indices = list(range(n)) + [n + j for j in range(32) if masks[row] & (1 << j)]
        expected = value[indices].float().mean(dim=0).half().repeat_interleave(4, dim=0)
        expected = expected.to(result.dtype).view(torch.uint8).flatten()
        assert torch.equal(result[row].view(torch.uint8), expected)


@torch.inference_mode()
def test_branching_matches_one_greedy_target_decision_at_a_time(search):
    """Exercise the real graph, including cache movement and request boundaries."""
    import copy

    from benchmarks.forktree.engine import Prototype
    from minillm.tokenizer import DEFAULT_MODEL, encode, tokenizer

    tk = tokenizer(DEFAULT_MODEL)
    prompts = [
        encode(tk, "Which NBA team is based in Toronto?"),
        encode(tk, "Give a Python example that uses a fixed-size ring buffer."),
        encode(tk, "A train travels 120 km in 90 minutes. Explain its speed in km/h."),
        encode(tk, "Copy this entire passage exactly. " + "A red cup on a blue table. " * 10),
    ]
    base = Prototype(Path(os.environ["MINILLM_FORK_WORK"]), DEFAULT_MODEL)
    try:
        base.share_capture_workspace()
        base.capture(ordered=True)
        branch = copy.copy(base)
        branch.capture(
            ordered=True,
            tables=search.tables,
            on=0.41,
            off=0.35,
            discount=0.30,
            local=True,
            fast_context=True,
        )
        assert branch.capture_stream is base.capture_stream
        assert branch.draft_graph.pool() == base.draft_graph.pool() == base.draft_pool
        assert branch.target_graph.pool() == base.target_graph.pool() == base.target_pool
        assert base.draft_pool != base.target_pool
        assert branch.target_graph is not base.target_graph
        assert branch.draft_graph is not base.draft_graph
        for prompt in prompts:
            # Bypass both the draft and prompt lookup. Only the root can commit.
            expected = [base.prefill(prompt)]
            while len(expected) < 128 and expected[-1] not in base.eos:
                base._copy_plan(expected[-1], [])
                base.target_graph.replay()
                assert base._host_commit(expected, 128, [], {}) == 1
            actual, meta = branch.generate(prompt, 128)
            assert actual == expected
            assert sum(meta["block_lengths"]) == len(actual) - 1
    finally:
        base.close()


def test_unseen_groups_match_the_frozen_split():
    from benchmarks.forktree.data import cases, digest
    from minillm.tokenizer import DEFAULT_MODEL

    work = os.environ.get("MINILLM_FORK_WORK")
    if not work or not (Path(work) / "ifeval").is_dir():
        pytest.skip("Set MINILLM_FORK_WORK to the prepared benchmark directory")
    pytest.importorskip("pyarrow")
    groups = cases(Path(work), DEFAULT_MODEL, remaining=True)
    prompts = [tuple(row["prompt"]) for rows in groups.values() for row in rows]
    assert len(set(prompts)) == len(prompts)
    for key, size, fingerprint in [
        (
            "fresh_instructions",
            225,
            "5976926554676e9909388a104d3b364c6136e2295c600b2c989fb40b6ad19234",
        ),
        ("fresh_math", 338, "947e9e1e79cd004d0b452e108f0cd2da2cdca2d248af2e67fdd4c602ef8d2110"),
        ("extra_math", 581, "e89fef452a0c6bdd8cd3026f8f3e2ddd07845d91d693bc283e17a062de05d352"),
    ]:
        assert len(groups[key]) == size
        assert digest(groups[key]) == fingerprint


def test_packed_lookup_preserves_overlap_order_and_rejects_unaligned_matches():
    from benchmarks.forktree.engine import _packed_ends, lookup, prompt_index

    repeated = [0] * 12
    packed = prompt_index(repeated, packed=True)
    assert list(_packed_ends(packed, [0] * 8)) == [8, 9, 10, 11]
    # The four-byte encoding of 256 shifted by one byte can look like 1.
    # Search neither consumes that false hit nor skips the next aligned one.
    prompt = [256] * 10 + [1] * 8 + [17] + [1] * 8
    key = [1] * 8
    packed = prompt_index(prompt, packed=True)
    assert list(_packed_ends(packed, key)) == [18]
    assert lookup(packed, prompt, key) == [17] + key


@pytest.mark.parametrize("size", [0, 7, 8, 9, 513, 8192])
def test_packed_prompt_copies_match_reference(size):
    from benchmarks.forktree.engine import lookup, prompt_index

    rng = random.Random(5090)
    tokens = [0, 1, 256, 65536, 128007, 151935, 8, 8, 6, 0, 808]
    prompt = (tokens * 20 + rng.choices(tokens, k=size))[:size]
    ref, compact = prompt_index(prompt), prompt_index(prompt, packed=True)
    for _ in range(50):
        end = rng.randint(0, size)
        reply = [151934] + prompt[max(0, end - rng.randint(1, 48)) : end]
        assert lookup(compact, prompt, reply) == lookup(ref, prompt, reply)


def test_verifier_switch_counts_committed_tokens_and_resets_each_request(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from benchmarks.forktree import engine

    p = object.__new__(engine.Prototype)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(engine, "lookup", lambda *_: [])
    p.prefill = lambda _: 1
    p.eos = (999,)
    p.cache = torch.empty(1, engine.WIDTH + 32)
    p.draft_graph = Mock()
    p.device_search = True
    # Each pass returns two more tokens. The new root isn't cached yet.
    p.search = SimpleNamespace(reset=Mock(), result=torch.tensor([2, 3, 4]))
    used = []
    p.target_graph = SimpleNamespace(replay=lambda: used.append("short"))
    large = SimpleNamespace(replay=lambda: used.append("long"))
    p.target_transition = (6, large)
    p.generate([10, 11, 12], 7)  # Three, five, seven positions already in KV.
    assert used == ["short", "short", "long"]
    used.clear()
    p.generate([1, 2, 3, 4], 9)  # Four, six, eight, ten.
    assert used == ["short", "long", "long", "long"]
    used.clear()
    p.target_transition = None
    p.generate([10, 11, 12], 7)
    assert used == ["short"] * 3

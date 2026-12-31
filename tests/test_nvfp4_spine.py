import ctypes as C
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.nvfp4 import attention, spine
from benchmarks.nvfp4.coverage import Coverage, ranks


def test_gate_query_and_previous_token_both_control_edge_score():
    # The two forecast steps have different gate inputs. The true previous
    # token at the second position has a negative outgoing value.
    seq = torch.tensor([0, 2, 1])
    ids = torch.tensor([[[1, 2], [1, 2]]])
    base = torch.tensor([[[1, 0], [0, 1]]], dtype=torch.bfloat16)
    send = torch.tensor([[0, 4], [0, 0], [0, -4]], dtype=torch.bfloat16)
    gains = torch.tensor([[0], [0], [1]], dtype=torch.bfloat16)
    queries = torch.tensor([[[2.0], [-10.0]]])
    assert ranks(seq, ids, base, (send, gains), queries=queries) == ([[2, 2]], [[1, 2]])
    queries[0, 1] = 2.0
    assert ranks(seq, ids, base, (send, gains), queries=queries) == ([[2, 2]], [[1, 1]])


def test_full_depth_still_requires_the_bonus_decision():
    trace = [(list(range(1, min(32, 33 - i))), 0) for i in range(33)]
    perfect = [[1] * 31] * len(trace)
    observation = Coverage()
    observation.add(trace, {"block_lengths": [32, 1]}, perfect, perfect, 128, depth=31)
    assert observation.passes["perfect_31"] == 2
    assert observation.passes["conditioned_chain"] == 2
    assert not observation.misses


def test_shadow_plans_only_credit_connected_children_and_reserve_last_decision():
    from benchmarks.nvfp4.diagnostics.recycling import decisions, walk

    nodes = [17, 3, 7, 4, 2] + [0] * 27
    parents = [-1, 0, 0, 1, 3] + [-1] * 27
    assert decisions((nodes, parents), [3, 4, 2, 6]) == 4
    assert decisions((nodes, parents), [7, 4, 2, 6]) == 2
    assert decisions((nodes, parents), [3, 4]) == 2
    assert decisions((nodes, parents), [9]) == 1
    assert walk((nodes, parents), [7, 4, 2, 6]) == (2, 2)
    assert walk((nodes, parents), [3, 4, 2, 6]) == (4, 4)


def test_ranked_misses_use_only_the_prefix_to_check_previous_occurrences():
    from benchmarks.nvfp4.diagnostics.recycling import SOURCES, attribute

    buckets = {k: Counter() for k in SOURCES}
    prompt = [2, 4]
    seq = [4, 4, 2, 7, 2, 6, 9]
    vocab = {2, 4, 6}
    attribute(buckets, prompt, seq, 0, 2, vocab, 1, 0)
    attribute(buckets, prompt, seq, 2, 1, vocab, 0, 2)
    attribute(buckets, prompt, seq, 3, 2, vocab, 0, 0)
    attribute(buckets, prompt, seq, 5, 1, vocab)
    assert buckets["earlier_reply"]["accepted"] == 2
    assert buckets["prompt_only"]["no_children_rank_1"] == 1
    assert buckets["new_token"]["misses"] == 2
    assert buckets["new_token"]["at_root"] == 1
    assert buckets["new_token"]["outside_vocabulary"] == 1
    assert buckets["new_token"]["outside_shortlist"] == 1
    with pytest.raises(ValueError, match="outside the draft"):
        attribute(buckets, prompt, seq, 2, 1, vocab, 1, 0)


def test_full_width_and_final_decisions_are_excluded_from_misses():
    from benchmarks.nvfp4.diagnostics.recycling import SOURCES, attribute

    buckets = {k: Counter() for k in SOURCES}
    seq = list(range(36))
    attribute(buckets, [], seq, 0, 32, set(seq))
    attribute(buckets, [], seq, 32, 3, set(seq))
    assert buckets["new_token"] == {"eligible": 33, "accepted": 33}
    with pytest.raises(ValueError, match="ranked continuation"):
        attribute(buckets, [], seq, 32, 3, set(seq), 0, 1)


@pytest.fixture(scope="module")
def work():
    folder = os.environ.get("MINILLM_NVFP4_WORK")
    if not folder or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    return Path(folder)


def test_pooling_changes_only_the_partition_of_128_draft_candidates():
    from benchmarks.nvfp4.benchmark import POLICIES

    base = POLICIES["mask4"]
    assert POLICIES["pool4"] == dict(base, buckets=8)
    assert base["buckets"] == 64 and base["shortlist"] == 128


def test_pooled_selection_matches_a_stable_bf16_sort_even_when_many_survive(work):
    torch.manual_seed(5090)
    lib = C.CDLL(str(work / "spine.so"))
    mapped = torch.randperm(98304, device="cuda")
    logits = torch.randn((31, 98304), device="cuda", dtype=torch.float16)
    # Round ties, signed zeros and all-negative rows must keep the first index.
    logits[0].zero_()
    logits[0, ::2].fill_(-0.0)
    logits[1].uniform_(-50.0, -0.125)
    logits[2, 0::3] = 65504
    logits[3].uniform_(1.0, 1.003)
    # Lower every score in one of the 16 partitions. More than 256 keys
    # must survive per region, forcing the fallback to use all registers.
    j = torch.arange(98304, device="cuda")
    partition = (j // 2 + j // 64 % 8) % 16
    logits[4].uniform_(0.0, 1.0)
    logits[4, partition == 0] = -100

    order = logits.bfloat16().view(31, 8, -1).argsort(dim=-1, descending=True, stable=True)
    indices = order[:, :, :16] + 12288 * torch.arange(8, device="cuda")[None, :, None]
    expected = mapped[indices.reshape(31, 128)]
    ids = torch.empty_like(expected)
    for _ in range(3):
        ids.fill_(-1)
        spine._pooled_ids(lib, logits, mapped, ids)
        assert torch.equal(ids, expected)
    with pytest.raises(ValueError):
        spine._pooled_ids(lib, logits.bfloat16(), mapped, ids)
    with pytest.raises(ValueError):
        spine._pooled_ids(lib, logits, mapped[:-1], ids)
    with pytest.raises(ValueError):
        spine._pooled_ids(lib, logits, mapped, ids[:, :64])


def test_bridge_normalization_uses_float32_and_handles_empty_rows(work):
    torch.manual_seed(5090)
    x = torch.randn((32, 4096), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    out = torch.empty_like(x)
    scale = torch.empty((32,), device=x.device, dtype=torch.float32)
    kernel = spine._unit[(32,)](x, out, scale, num_warps=8)
    assert "f64" not in kernel.asm["ttir"]
    expected = x.float().square().mean(-1).clamp_min(1.2e-38).sqrt()
    torch.testing.assert_close(scale, expected, atol=0, rtol=1e-6)
    torch.testing.assert_close(
        out.float(), x.float() / (expected[:, None] + 1e-6), atol=0, rtol=0.005
    )


def test_fp8_read_preserves_the_final_edge_input_and_compensates_scale(work):
    torch.manual_seed(5090)
    x = torch.randn((32, 4096), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].zero_()
    x[1, 0] = 1.0
    out, ref = torch.empty_like(x), torch.empty_like(x)
    small = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    rms = torch.empty(32, device=x.device, dtype=torch.float32)
    spine._unit[(32,)](x, ref, rms, num_warps=8)
    spine._unit[(32,)](x, out, rms, None, small, num_warps=8)
    assert torch.equal(out, ref)
    assert torch.isfinite(small.float()).all()
    assert small.float().amax() == 256
    packed = spine._pack_bridge(torch.randn(1024, 4096, device=x.device), 4.0)
    got = spine._project_bridge(small, packed, torch.ones((), device=x.device))
    expected = small.float() / 4 @ (packed[0].float() * packed[1] * 4).T
    torch.testing.assert_close(got.float(), expected, rtol=0.006, atol=0.02)


def test_fp8_bridge_messages_saturate_and_keep_full_query(work):
    values = torch.zeros((32, 1536), device="cuda", dtype=torch.bfloat16)
    values[0, 1024:] = 2048
    values[1, 1024:] = -2048
    values[3, :512] = 12
    bias = torch.zeros(512, device=values.device, dtype=values.dtype)
    messages = torch.empty((32, 512), device=values.device, dtype=torch.float8_e4m3fn)
    query = torch.empty((31, 512), device=values.device, dtype=torch.float32)
    spine._message[(32,)](values, bias, messages, query, True, num_warps=2)
    assert messages.float()[:3, 0].tolist() == [0, 448, -448]
    assert torch.equal(query, values[1:, :512].float())


@pytest.mark.parametrize("start", (1, 119, 511))
def test_draft_sees_prefix_and_only_earlier_rows_including_itself(work, start):
    torch.manual_seed(5090)
    q = torch.randn(1, 32, 32, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 1184, 8, 128, device="cuda", dtype=torch.bfloat16)
    n = start + 32
    k[n:] = v[n:] = float("nan")
    positions = torch.arange(32, device="cuda") + start
    cache = SimpleNamespace(keys=k, values=v)
    got = attention.draft(q, cache, positions, causal=True)
    keys, values = [t[:n].repeat_interleave(4, dim=1).transpose(0, 1).float() for t in (k, v)]
    logits = q.float().transpose(1, 2) @ keys.transpose(1, 2) / 128**0.5
    future = torch.arange(n, device="cuda") > positions[:, None]
    ref = (logits.masked_fill(future, -torch.inf).softmax(-1) @ values).transpose(1, 2)
    assert (got.float() - ref).norm() / ref.norm() < 0.005
    # Mutate the odd row of a two-query tile. The adjacent row cannot see it.
    v[start + 15 :] = -3
    again = attention.draft(q, cache, positions, causal=True)
    assert torch.equal(got[:, :15], again[:, :15])
    assert not torch.equal(got[:, 15:], again[:, 15:])


def test_causal_tree_can_fill_31_future_slots(work):
    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    search = spine.Tree(p, work)
    ids = torch.arange(31 * 128, device="cuda").reshape(31, 128)
    values = torch.zeros_like(ids, dtype=torch.bfloat16)
    bias = torch.zeros(31, 128, 128, device="cuda", dtype=torch.bfloat16)
    previous = 0
    chain = [321]
    for i in range(31):
        following = (i + 1) * 47 % 128
        bias[i, previous, following] = 60
        previous = following
        chain.append(i * 128 + following)
    query = torch.empty(31, 512, device="cuda")
    root = torch.tensor([chain[0]], device="cuda")
    tree = torch.empty(3, 32, device="cuda", dtype=torch.long)
    search.plan(root, ids, values, bias, tree, query=query)
    assert tree[0].tolist() == chain
    assert tree[1].tolist() == list(range(32))
    assert search.parents.tolist() == list(range(-1, 31))
    with pytest.raises(ValueError):
        search.plan(root, ids[:15], values, bias, tree, query=query)


def test_terminal_ids_can_stop_at_the_parent_without_spending_a_slot(work):
    from benchmarks.nvfp4.benchmark import POLICIES

    assert POLICIES["nonterminal4"] == dict(POLICIES["prefix4"], exclude_draft_stops=True)
    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    search = spine.Tree(p, work, costs=spine.prices(adaptive=True))
    search.reset([20], 21, 64)
    ids = torch.arange(128, device="cuda").repeat(31, 1)
    h = torch.ones((31, 4096), device="cuda", dtype=torch.bfloat16)
    head = torch.zeros((128, 4096), device="cuda", dtype=torch.float16)
    head[:3, 0] = torch.tensor([9.0, 10.0, 8.0], device="cuda")
    query = torch.zeros((31, 512), device="cuda")
    bias = torch.zeros((31, 128, 128), device="cuda", dtype=torch.bfloat16)
    root = torch.tensor([21], device="cuda")

    def propose(stop_a, stop_b):
        scores = torch.empty_like(ids, dtype=torch.bfloat16)
        tree = torch.empty(3, 32, device="cuda", dtype=torch.long)
        spine._base_score[(ids.numel(),)](h, h[0], head, ids, scores, 128, stop_a, stop_b)
        search.plan(root, ids, scores, bias, tree, query=query)
        return scores, tree[0]

    ordinary, control = propose(-1, -1)
    assert control[1] == 1
    scores, tokens = propose(0, 1)
    assert torch.isneginf(scores[:, :2]).all()
    assert torch.equal(scores[:, 2:], ordinary[:, 2:])
    assert tokens[1] == 2
    assert (tokens >= 2).all()
    assert (search.parents[1:] >= 0).all()


@pytest.mark.parametrize("width", [16, 32, 48, 64])
def test_wider_spine_tree_preserves_all_covered_ancestors(work, width):
    from benchmarks.nvfp4.diagnostics.trees import SpineTree

    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    search = SpineTree(p, work, width)
    ids = torch.arange(31 * 128, device="cuda").reshape(31, 128)
    values = torch.zeros_like(ids, dtype=torch.bfloat16)
    bias = torch.zeros(31, 128, 128, device="cuda", dtype=torch.bfloat16)
    bias[:, :, 7] = 80
    tree = torch.empty(3, width, device="cuda", dtype=torch.long)
    query = torch.zeros(31, 512, device="cuda")
    root = torch.tensor([451], device="cuda")
    search.plan(root, ids, values, bias, tree, query=query)
    n = min(width, 32)
    assert tree[0, :n].tolist() == [451] + [7 + i * 128 for i in range(n - 1)]
    assert tree[1].max().item() == n - 1
    assert search.path(tree)[n - 1, :n].tolist() == list(range(n))
    with pytest.raises(ValueError, match="Mismatched"):
        search.plan(root, ids, values, bias[:, :, :64], tree, query=query)


def _scheduled_reference(root, scores, transitions, bands, width=32, hints=()):
    """Build the same paths by pushing every child into a CPU heap."""
    from heapq import heappop, heappush

    pending = [(0.0, 0, -1, 0)]
    nodes = []
    while len(nodes) < width:
        price, depth, parent, column = heappop(pending)
        token = root if parent < 0 else (depth - 1) * 128 + column
        slot = len(nodes)
        mask = (1 << slot) | (nodes[parent][3] if slot else 0)
        nodes.append((token, depth, parent, mask))
        if slot + 1 == width or depth == 31:
            continue
        inv, edge, mass, gap, constant = bands[0 if depth == 0 else 1 if depth < 4 else 2]
        logits = scores[depth] + edge * transitions[depth, column]
        for previous, child, bonus in set(hints):
            if previous == token and child // 128 == depth:
                logits[child % 128] += bonus
        logits *= inv
        offset = logits.max()
        base = price + constant + mass * float((logits - offset).exp().sum().log())
        for i, d in enumerate((offset - logits).tolist()):
            heappush(pending, (base + gap * d, depth + 1, slot, i))
    return nodes


def test_price_parameters_are_recorded_with_the_policy():
    from benchmarks.nvfp4.benchmark import POLICIES, uses_spine

    fixed = POLICIES["fixed4"]
    adaptive = POLICIES["adaptive4"]
    assert all(uses_spine(name) for name in ("spine4", "fixed4", "adaptive4"))
    assert not uses_spine("quick4")
    assert fixed["tree_prices"] == [adaptive["tree_prices"][0]] * 3
    assert fixed["previous_pass_cutoff"] is None
    assert adaptive["previous_pass_cutoff"] == 8
    assert fixed["temperature"] is None and adaptive["temperature"] is None


@pytest.mark.parametrize("slots", [None, 16, 32, 48, 64])
def test_scheduled_tree_reads_previous_commit_and_resets(work, slots):
    from benchmarks.nvfp4.diagnostics.trees import SpineTree

    torch.manual_seed(5090)
    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    costs = spine.prices(adaptive=True)
    search = spine.Tree(p, work, costs=costs)
    width = slots or 32
    if slots is not None:
        search = SpineTree(p, work, slots, costs=search.costs)
    ids = torch.arange(31 * 128, device="cuda").reshape(31, 128)
    scores = (torch.randn((31, 128)) * 3.25).bfloat16()
    bias = (torch.randn((31, 128, 128)) * 2.0).bfloat16()
    root = torch.tensor([5404], device="cuda")
    values, transitions = scores.cuda(), bias.cuda()
    query = torch.empty(31, 512, device="cuda")
    tree = torch.empty(3, width, device="cuda", dtype=torch.long)
    expected = [_scheduled_reference(5404, scores.double(), bias.double(), v, width) for v in costs]
    assert len({tuple(sequence) for sequence in expected}) == 3
    for previous, mode in [(None, 0), (1, 1), (8, 1), (9, 2), (32, 2), (None, 0)]:
        if previous is None:
            search.reset([51, 28], 5404, 512)
            assert search.result[0].item() == 0
        else:
            search.result[0] = previous
        search.plan(root, ids, values, transitions, tree, query=query)
        tokens, depths, parents, masks = zip(*expected[mode], strict=True)
        assert tree[0].tolist() == list(tokens)
        assert tree[1].tolist() == list(depths)
        assert search.parents.tolist() == list(parents)
        if slots is None:
            assert tree[2].tolist() == list(masks)
        else:
            path = search.path(tree).tolist()
            for i, mask in enumerate(masks):
                ancestors = [j for j in range(i + 1) if mask & (1 << j)]
                assert path[i][: depths[i] + 1] == ancestors
    costs[0][0][3] = -1
    with pytest.raises(ValueError, match="Invalid tree prices"):
        spine.Tree(p, work, costs=costs)


@pytest.mark.parametrize("parallel", [False, True])
def test_recycling_matches_parent_child_pairs_and_forgets_the_previous_request(
    work, monkeypatch, parallel
):
    from benchmarks.forktree.native import Search
    from benchmarks.nvfp4.benchmark import POLICIES

    cfg = POLICIES["recycle4"]
    assert cfg == dict(POLICIES["qkv4"], pair_bonus=3.0)
    assert POLICIES["parallel4"] == dict(cfg, parallel_prices=True)
    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    bands = cfg["tree_prices"]
    planner = spine.Tree(
        p, work, costs=bands, pair_bonus=cfg["pair_bonus"], parallel_prices=parallel
    )
    tree = torch.zeros((3, 32), device="cuda", dtype=torch.long)
    choices = torch.zeros(32, device="cuda", dtype=torch.long)
    # The first slot is the old root. Slot 2 repeats a pair and slot 5
    # is unused prompt-copy padding. Slot 3 has an unrelated parent token.
    tree[0, :6] = tree.new_tensor([5404, 5404, 5404, 77, 1, 5404])
    choices[:6] = choices.new_tensor([1, 2, 2, 0, 130, 3])
    planner.parents.fill_(-1)
    planner.parents[1:5].fill_(0)

    # Drive the real GPU recording step independently of the target KV copy.
    def commit(search, *args):
        search.result[0] = 1

    monkeypatch.setattr(Search, "commit", commit)
    planner.commit(tree, choices, None, None, None, None, None)
    assert planner.pairs[:6, 0].tolist() == [5404, 5404, 5404, 77, 1, -1]
    hints = [(5404, 1, 3), (5404, 2, 3), (77, 0, 3), (1, 130, 3)]
    torch.manual_seed(814)
    scores = (torch.randn((31, 128)) * 3).bfloat16()
    scores[:2] -= 20
    scores[0, :4] = torch.tensor([1.75, 0.0, -1.0, 1.5])
    scores[1, [0, 2]] = torch.tensor([1.5, 0.5], dtype=torch.bfloat16)
    bias = (torch.randn((31, 128, 128)) * 0.25).bfloat16()
    root = choices.new_tensor([5404])
    ids = torch.arange(31 * 128, device="cuda").view(31, 128)
    query = torch.empty(31, 512, device="cuda")
    for previous in (1, 9, 0):
        if previous:
            planner.result[0] = previous
        else:
            planner.reset([1, 2], 5404, 512)
        planner.plan(root, ids, scores.cuda(), bias.cuda(), tree, query=query)
        expected = _scheduled_reference(
            5404,
            scores.double(),
            bias.double(),
            bands[2 if previous == 9 else int(bool(previous))],
            hints=hints if previous else (),
        )
        tokens, depths, parents, masks = zip(*expected, strict=True)
        assert tokens[1] == (1 if previous else 0)
        assert tree.tolist() == [list(tokens), list(depths), list(masks)]
        assert planner.parents.tolist() == list(parents)
    for costs, bonus in [(None, 1), (bands, -1), (bands, float("nan"))]:
        with pytest.raises(ValueError, match="pair bonus"):
            spine.Tree(p, work, costs=costs, pair_bonus=bonus)
    with pytest.raises(ValueError, match="require pair reuse"):
        spine.Tree(p, work, costs=bands, parallel_prices=True)


def test_parallel_prices_match_serial_with_tied_children_and_terminal_exclusions(work):
    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    torch.manual_seed(841)
    bands = spine.prices(adaptive=True)
    serial, parallel = [
        spine.Tree(p, work, costs=bands, pair_bonus=3.0, parallel_prices=k) for k in (False, True)
    ]
    root = torch.tensor([99], device="cuda")
    ids = torch.arange(128, device="cuda").expand(31, -1).contiguous()
    query = torch.empty(31, 512, device="cuda")
    tree = torch.empty((3, 32), device="cuda", dtype=torch.long)
    for i in range(24):
        scores = torch.randint(-6, 6, (31, 128), device="cuda").bfloat16()
        bias = torch.randint(-3, 3, (31, 128, 128), device="cuda").bfloat16()
        scores[:, :2] = -float("inf")
        if i % 2:
            scores[:, 3] += 16
        serial.pairs.random_(128)
        parallel.pairs.copy_(serial.pairs)
        for planner in (serial, parallel):
            planner.result[0] = [0, 1, 8, 9, 12, 32][i % 6]
            planner.plan(root, ids, scores, bias, tree, query=query)
            if planner is serial:
                expected = tree.clone()
        assert torch.equal(expected, tree)
        assert torch.equal(serial.parents, parallel.parents)


@pytest.mark.parametrize("policy", ["spine4", "fixed4", "adaptive4", "recycle4"])
def test_spine_diagnostics_capture_the_selected_planner(policy):
    from benchmarks.nvfp4.benchmark import capture_spine, spine_parser

    cli = spine_parser("measure")
    args = cli.parse_args(["--policy", policy, "--out", "experiment.json"])
    planners = {"fixed4": object(), "adaptive4": object(), "recycle4": object()}
    ordinary = object()
    recorded = {}
    p = SimpleNamespace(
        spine=SimpleNamespace(search=ordinary), priced=planners, capture=recorded.update
    )
    capture_spine(p, args.policy)
    assert recorded == {
        "search": ordinary if policy == "spine4" else planners[policy],
        "ordered": True,
        "fast_context": True,
    }


def test_report_uses_the_active_draft_depth():
    from benchmarks.nvfp4.benchmark import POLICIES
    from benchmarks.nvfp4.report import validate

    def trial(name, count, copy=False):
        row = {
            "index": 0,
            "output_ids": list(range(count)),
            "terminal_id": 151645,
            "block_lengths": [count],
            "lookup_rounds": [copy],
        }
        control = dict(row, block_lengths=[1] * count, lookup_rounds=[False] * count)
        return [
            {
                "policies": {k: POLICIES[k] for k in ("compact", name)},
                "groups": {"math": {"rows": {"compact": [control], name: [row]}}},
            }
        ]

    validate(trial("spine4", 32), {})
    validate(trial("adaptive4", 32), {})
    validate(trial("quick4", 16), {})
    validate(trial("quick4", 32, copy=True), {})
    for name, count in (("quick4", 17), ("spine4", 33)):
        with pytest.raises(ValueError, match="Impossible number"):
            validate(trial(name, count), {})

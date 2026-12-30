import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.nvfp4.diagnostics import drivers, paths, prices, trees, widths


def test_gpu_timeline_charges_overlaps_once_and_excludes_gaps():
    from benchmarks.nvfp4.profile import kernel_timeline

    intervals = [
        ("projection", 2, 10),
        ("hidden", 4, 7),
        ("normalization", 6, 12),
        ("next", 11, 14),
        ("after gap", 19, 21),
    ]
    kernels, overlap = kernel_timeline(intervals)
    assert kernels == [
        (name, t) for (name, _, _), t in zip(intervals, [8, 0, 2, 2, 2], strict=True)
    ]
    assert overlap == 8
    assert sum(t for _, t in kernels) + overlap == sum(end - start for _, start, end in intervals)


@pytest.mark.parametrize("start,end", [(0, 5), (6, 5), (2, float("nan")), (2, float("inf"))])
def test_gpu_timeline_rejects_invalid_intervals(start, end):
    from benchmarks.nvfp4.profile import kernel_timeline

    with pytest.raises(ValueError, match="GPU intervals"):
        kernel_timeline([("first", 1, 2), ("next", start, end)])


def test_speed_decomposition_charges_prefill_and_output_limit():
    local = {
        "requests": 2,
        "visible_tokens": 12,
        "seconds": 0.5,
        "tokens_s": 24,
        "at_limit": 1,
        "decode": {"passes": 3, "decisions": 11},
    }
    other = {"requests": 2, "visible_tokens": 10, "seconds": 1.0, "tokens_s": 10, "at_limit": 0}
    row = {"matched_requests": 2, "returned_decisions_after_prefill": 10, "raw": {"drafts": 5}}
    stats = drivers.split(local, other, [row])
    assert stats["progress_ratio"] == pytest.approx(11 / 6)
    assert stats["wall_cost_ratio"] == pytest.approx(1.2)
    assert stats["visible_token_correction"] == pytest.approx(12 / 11)
    assert stats["tokens_s_ratio"] == pytest.approx(2.4)
    with pytest.raises(ValueError):
        drivers.split(local, other, [{**row, "matched_requests": 1}])
    with pytest.raises(ValueError):
        drivers.split(local, {**other, "at_limit": 1}, [row])


def test_time_sensitivity_includes_prefill_and_nested_costs():
    local = {"decode": {"passes": 2, "decisions_per_pass": 3.0, "ttft_fraction": 0.25}}
    phases = {
        "passes": 2,
        "decisions_per_pass": 3.0,
        "gpu_ms": 4,
        "milliseconds": {"propose": 1, "verify": 3},
    }
    profile = {"mlp_projections": 2, "attention": 1, "target_head_and_rerank": 0.5, "verifier": 4}
    stats = drivers.sensitivity(local, phases, profile)
    assert stats["verify"]["wall_share"] == pytest.approx(0.75 * 0.75)
    assert stats["mlp_projections"]["wall_share"] == pytest.approx(0.75 * 0.75 / 2)
    assert stats["prefill"]["speedup_if_time_halved"] == pytest.approx(1 / 0.875)
    with pytest.raises(ValueError):
        drivers.sensitivity(local, {**phases, "passes": 3}, profile)


def test_layout():
    for m in (16, 32, 48, 64):
        rows = widths.layout(m)
        assert len(rows) == m and rows == widths.layout(64)[:m]
        for i, row in enumerate(rows):
            assert row[-1] == i and 1 <= len(row) <= 16
            assert all(rows[ancestor] == row[: idx + 1] for idx, ancestor in enumerate(row))


def test_static_prices():
    samples = {k: {"median_ms": {"16": 2, "32": 3, "48": 3.5, "64": 5}} for k in (32, 128)}
    row = {"ttft_ms": 1.0, "total_ms": 13.0, "output_ids": [42] * 4, "block_lengths": [1, 1, 1]}
    trace = [([36], 0), ([], 0), ([], 0)]
    model = prices.model(samples, [(trace, None)], [row], [100])
    assert model["32"]["estimated_tokens_s"] == pytest.approx(4000 / 13)
    assert model["48"]["passes"] == 2
    assert model["48"]["estimated_tokens_s"] == pytest.approx(4000 / 10)
    assert model["16"]["estimated_tokens_s"] == pytest.approx(4000 / 10)
    assert model["oracle"]["estimated_tokens_s"] == pytest.approx(4000 / 8.5)
    assert model["oracle"]["width_counts"] == {16: 1, 48: 1}


def test_copy():
    samples = {k: {"median_ms": {"16": 2, "32": 3, "48": 3.5, "64": 5}} for k in (32, 128)}
    row = {"ttft_ms": 1.0, "total_ms": 5.0, "output_ids": [42] * 3, "block_lengths": [2]}
    trace = [([], 2), ([], 0)]
    result = prices.model(samples, [(trace, None)], [row], [200])
    for entry in result.values():
        assert entry["estimated_tokens_s"] == pytest.approx(600)
        assert entry["width_counts"] == {32: 1}


@pytest.fixture(scope="module")
def work():
    folder = os.environ.get("MINILLM_NVFP4_WORK")
    if not folder or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    return Path(folder)


@pytest.mark.parametrize("n", [16, 32, 48, 64])
def test_full_width_path_and_cache_commit(n, work):
    # Follow a chain through the far end of the row allocation, including
    # rows above 31. A stop at the leaf must be returned without a KV entry.
    cfg = SimpleNamespace(products=SimpleNamespace(lib=None), mapping=None)
    zero = torch.zeros(1024, 4, dtype=torch.bfloat16, device="cuda")
    plan = trees.Tree(cfg, (zero, zero), work, n)
    tree = torch.zeros(3, n, dtype=torch.long, device="cuda")
    tree[0] = torch.arange(n, device="cuda") + 200
    plan.parents.fill_(-1)
    slots = [0, n // 2, n - 1]
    answers = torch.zeros(n, dtype=torch.long, device="cuda")
    for i, s in enumerate(slots):
        tree[1, s] = i
        if i:
            plan.parents[s] = slots[i - 1]
            answers[slots[i - 1]] = tree[0, s]
    answers[slots[-1]] = 151645
    assert plan.path(tree)[-1, :3].tolist() == slots
    start = 11
    span = start + n
    cache = (
        torch.arange(span, device="cuda", dtype=torch.int16)[None, :, None]
        .expand(82, -1, 1024)
        .contiguous()
    )
    lengths = torch.tensor([0, start + n], device="cuda", dtype=torch.int32)
    pos = torch.arange(start, span, device="cuda")
    buf = torch.zeros(1, 15, device="cuda", dtype=torch.long)
    plan.reset([0] * start, 200, 32)
    plan.commit(tree, answers, pos, lengths, buf, cache, (151643, 151645))
    assert plan.result[:4].tolist() == [3, 200 + n // 2, 200 + n - 1, 151645]
    assert buf[0, 0].item() == 151645
    assert pos.tolist() == list(range(start + 3, span + 3))
    assert lengths.tolist() == [0, start + n + 3]
    assert cache[:, :start, :].equal(
        torch.arange(start, device="cuda")[None, :, None].expand(82, -1, 1024)
    )
    for j, src in enumerate(slots):
        assert (cache[:, start + j] == start + src).all()


@pytest.mark.parametrize("n", [16, 32])
def test_chain_tracks_parent_indices_across_depths(n, work):
    m = 512
    root = torch.tensor([321], device="cuda")
    ids = torch.arange(m * 15, device="cuda").reshape(15, m)
    values = torch.zeros_like(ids, dtype=torch.bfloat16)
    bias = torch.zeros(15, m, m, dtype=torch.bfloat16, device="cuda")
    prev = 0
    target = [321]
    for d in range(15):
        nxt = ((d + 1) * 373) % m
        bias[d, prev, nxt] = 1
        target.append(d * m + nxt)
        prev = nxt
    tree = torch.empty((3, n), dtype=torch.long, device="cuda")
    parents = torch.empty(n, dtype=torch.int32, device="cuda")
    paths._chain[(1,)](root, ids, values, bias, tree, parents, m, n, num_warps=1)
    assert tree[0, :16].tolist() == target
    assert tree[1, :16].tolist() == list(range(16))
    assert parents.tolist() == [*range(-1, 15), *([-1] * (n - 16))]


def test_large_tree_reserves_warmup_space_without_changing_timed_limits(tmp_path, monkeypatch):
    from benchmarks.forktree import benchmark

    calls = []

    def run(prompt, limit):
        calls.append((len(prompt), limit))
        return [1] * limit, {}

    monkeypatch.setattr(benchmark, "metadata", dict)
    benchmark.evaluate(
        {"wide": run},
        "mix",
        {"instructions": [{"index": 1, "prompt": [2, 3]}]},
        0,
        tmp_path / "test.json",
        policies={"wide": {}},
        groups=["instructions"],
        warmup_limit=96,
    )
    assert calls == [(1024, 96), (2, 512)]


def test_joint_replay_charges_the_entire_path_and_forces_prompt_copy_width():
    from benchmarks.nvfp4.diagnostics.routing import choose, walk

    left = [([1], 0), ([], 0), ([], 0), ([], 2), ([], 0)]
    right = [([], 0), ([32], 0), ([1], 0), ([], 2), ([], 0)]
    prices = [{32: [1.0] * 5, 64: [1.1] * 5}, {32: [1.05] * 5, 64: [1.1] * 5}]
    assert walk(left, 32) == [2, 1, 2]
    assert walk(right, 32) == [1, 1, 2, 1]
    assert walk(right, 64) == [1, 2, 2]
    cost, counts = choose([left, right], prices, (32, 64))
    assert cost == pytest.approx(3)
    assert counts == {"quick4_32": 3}
    # End the first pass where only the other proposer is strong.
    right[2] = ([1, 32], 0)
    cost, counts = choose([left, right], prices, (32, 64))
    assert cost == pytest.approx(2.1)
    assert counts == {"quick4_32": 1, "spine4_64": 1}
    with pytest.raises(ValueError, match="Prompt-copy"):
        choose([left, [([], 0)] * 5], prices, (32,))


def test_draft_replay_keeps_the_observed_width_32_wall_time():
    from benchmarks.nvfp4.diagnostics.routing import study

    trace = [([1], 0), ([], 0), ([], 0)]
    row = {
        "index": 1,
        "output_ids": [3, 2, 1],
        "terminal_id": 151645,
        "block_lengths": [2, 1],
        "ttft_ms": 1.0,
        "total_ms": 9.0,
    }
    record = ([trace, trace], [row, row], 1)
    results = study([record], {32: [1.0, 2.0, 3.0, 4.0]})
    assert results["tokens_s"]["oracle_joint"] == pytest.approx(3000 / 9)
    assert results["oracle_decisions_per_pass"]["oracle_draft"] == 1.5
    with pytest.raises(ValueError, match="identical"):
        study([([trace, trace], [row, {**row, "terminal_id": 151643}], 1)], {32: [3.0] * 4})


@pytest.mark.parametrize(
    "projection", ["void product<32>", "void fused_mlp<32, false>", "void staged::product<32>"]
)
@pytest.mark.parametrize("select", ["_proposal_ids", "shortlist::pool_candidates"])
@pytest.mark.parametrize("fused", [False, True])
def test_proposal_breakdown_counts_each_event_once(projection, select, fused):
    from benchmarks.nvfp4.profile import draft_cost

    block = [
        "void distributed<16>",
        "_decode",
        "void distributed<16>",
        projection,
        "void distributed<16>",
        "_unit",
        "gemm",
        "_code",
        "gemm",
        "_message",
        "gemm",
        "_inject",
    ]
    if fused:
        block[-4:] = ["bridge::send", "void bridge::write"]
    events = [
        "embedding",
        *(block * 5),
        "_norm",
        "gemm",
        "void product<32>",
        select,
        "_edges",
        "_base_score",
        "bmm",
        "build_tree",
        "cache",
    ]
    result = draft_cost(events, [1.0] * len(events), len(events) - 7, len(events) - 2)
    assert sum(result.values()) == len(events) - 1
    assert result["proposal_products"] == 20
    assert result["proposal_attention"] == 5
    assert result["proposal_bridges"] == (25 if fused else 35)
    assert result["proposal_tree"] == 1
    assert result["proposal_rescore"] == 1
    events[-2:-1] = ["prepare_edges", "prepared_tree"]
    result = draft_cost(events, [1.0] * len(events), len(events) - 8, len(events) - 2)
    assert sum(result.values()) == len(events) - 1
    assert result["proposal_tree"] == 2


def test_measured_weight_budget_changes_one_cost_at_a_time():
    from benchmarks.nvfp4.diagnostics.budget import PROJECTIONS, model

    trial = {
        "decode": {
            "decisions": 50,
            "decisions_per_pass": 5,
            "passes": 10,
            "pass_ms": 4,
            "ttft_seconds": 0.01,
        },
        "seconds": 0.05,
        "visible_tokens": 51,
    }
    profile = {k: 0.8 for k in PROJECTIONS}
    read = {
        "read": {"gb_s": 1000},
        "projection": {k: {"payload_bytes": 500_000_000} for k in PROJECTIONS},
    }
    reuse = {
        k: {
            "weight_bytes": 450_000_000,
            "scale_bytes": 50_000_000,
            "identical_bytes": 16,
            "timings": {"full": {"median_ms": 0.7}},
        }
        for k in PROJECTIONS
    }
    report = model(trial, profile, read, reuse)
    case = report["scenarios"]
    assert case["observed"]["tokens_s"] == 1020.0
    assert case["mlp_at_read_rate"]["seconds"] == pytest.approx(0.044)
    assert case["all_at_read_rate"]["seconds"] == pytest.approx(0.038)
    assert case["plus_one_decision"]["seconds"] == pytest.approx(0.01 + 0.04 * 5 / 6)
    assert report["extra_decisions_to_pay_for_100us"] == 0.125
    reuse["down"]["striped"] = True
    with pytest.raises(ValueError, match="stripes"):
        model(trial, profile, read, reuse)
    read["projection"]["down"]["striped"] = True
    reuse["down"]["scale_bytes"] += 1
    with pytest.raises(ValueError, match="payload"):
        model(trial, profile, read, reuse)


def test_precision_costs_include_scale_bytes_and_charge_prompt_time():
    from benchmarks.nvfp4.benchmark import POLICIES
    from benchmarks.nvfp4.diagnostics.budget import COMPACT, precision_costs

    trials = {
        key: {
            "visible_tokens": 100,
            "decode": {"passes": 20, "decisions": 100, "pass_ms": 4, "ttft_seconds": 0.02},
        }
        for key in ("halfspine", "compact", "spine4")
    }
    data = precision_costs(trials, 1600, 1000)
    assert data["bytes"]["FP16"] == 2 * data["bytes"]["FP8"]
    assert data["bytes"]["NVFP4"] == data["bytes"]["FP8"] / 16 * 9
    assert data["projection_weights"] == 6_945_767_424
    p = data["policies"]["spine4"]
    assert p["ms_available_at_current_progress"] == 4
    assert p["decisions_per_pass_at_current_cost"] == 5
    assert p["tokens_s_if_only_reading"] == pytest.approx(
        100 / (0.02 + p["projection_read_ms"] / 50)
    )
    assert data["policies"]["halfspine"]["decisions_per_pass_if_only_reading"] > 10
    other = precision_costs(trials, 1600, 6000)
    assert other["policies"]["spine4"]["decisions_per_pass_if_only_reading"] is None
    assert set(COMPACT) == {k for k, v in POLICIES.items() if v.get("compact_scales")}
    trials.update(dict.fromkeys(COMPACT, trials["spine4"]))
    with pytest.raises(ValueError, match="compact"):
        precision_costs(trials, 1600, 1000)
    saved = 97_124_352
    packed = data["bytes"]["NVFP4"] - saved
    skipped = 6144 * 4096 // 64 * 35
    with pytest.raises(ValueError, match="skipped"):
        precision_costs(trials, 1600, 1000, compact_bytes=packed)
    result = precision_costs(trials, 1600, 1000, compact_bytes=packed, precomputed_bytes=skipped)
    for k in COMPACT:
        if POLICIES[k].get("first_qkv"):
            assert result["policies"][k] == result["policies"]["token_table4"]
        else:
            assert result["policies"][k] == result["policies"]["lean4"]
    assert result["policies"]["token_table4"]["projection_read_ms"] == pytest.approx(
        (packed - skipped) / 1.6e9
    )
    assert result["policies"]["lean4"]["projection_read_ms"] == pytest.approx(
        p["projection_read_ms"] - saved / 1.6e9
    )


def test_forced_walks_compare_the_same_stops_and_visible_tokens_by_workload():
    def group(n, passes):
        return {"decisions_after_prefill": n, "passes": passes, "requests": 1}

    by_task = {"math": group(32, 4), "instructions": group(12, 3)}
    ref = {"reference_sha": "abc", "groups": by_task}
    our = {
        "reference_sha": "abc",
        "groups": {"math": {"p": group(32, 3)}, "instructions": {"p": group(12, 1)}},
    }
    vals = drivers.same_replies("p", our, ref)
    assert vals["primary"]["progress_ratio"] == 7 / 4
    assert vals["primary"]["candidate_decisions_per_pass"] == 11
    assert vals["instructions"]["progress_ratio"] == 3
    with pytest.raises(ValueError, match="same FP16"):
        drivers.same_replies("p", our, {**ref, "reference_sha": "def"})
    by_task["math"] = group(31, 4)
    with pytest.raises(ValueError, match="lengths differ"):
        drivers.same_replies("p", our, ref)


@pytest.mark.parametrize("n", [16, 32, 48, 64])
def test_shortlist_projection_uses_the_same_blas_shape(n, work):
    # A single different rounding can evict the true winner from a bucket.
    # Reordering identical rows or moving them into a second group must be safe.
    gen = torch.Generator(device="cuda").manual_seed(5090)
    options = {"device": "cuda", "dtype": torch.float16, "generator": gen}
    features = torch.randn(4096, 1536, **options)
    x = torch.randn(32, 4096, **options)
    indices = (torch.arange(n, device="cuda") * 11 + 5) % 32
    actual = widths.Engine._shortlist_input(x[indices], features)
    assert torch.equal(actual, (x @ features)[indices])


def test_profile_holdout_samples_only_the_two_timed_groups():
    from benchmarks.forktree.data import digest
    from benchmarks.nvfp4.profile import LENGTHS, windows

    inputs = {}
    groups = {}
    for label, targets in LENGTHS.items():
        name = f"fresh_{label}"
        inputs[name] = [{"index": i, "prompt": [0] * t} for i, t in enumerate(targets)]
        rows = [
            {"index": i, "lookup_rounds": [False] * 12, "block_lengths": [1] * 12}
            for i in range(len(targets))
        ]
        groups[name] = {"input_sha": digest(inputs[name]), "rows": {"trial": rows}}
    groups["extra_math"] = {}
    records = list(windows({"groups": groups}, inputs, "trial", fresh=True))
    assert len(records) == len({(group, row["index"]) for group, row, *_ in records}) == 8
    assert {row[0] for row in records} == {"fresh_math", "fresh_instructions"}
    with pytest.raises(ValueError, match="same workload"):
        drivers.report({}, {"cohort": "primary"}, {"cohort": "fresh"}, [])

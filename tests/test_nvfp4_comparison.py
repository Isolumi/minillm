import json
from types import SimpleNamespace

import pytest

from benchmarks.forktree.data import digest
from benchmarks.nvfp4.comparison import paired, protocol, rival, rival_counts, stage


def result(ids, elapsed=1, stop=151645):
    return {"index": 42, "output_ids": ids, "total_ms": elapsed, "terminal_id": stop}


def test_offline_scoring_never_exports_answers():
    item = {"index": 42, "prompt": [1, 2, 3], "expected": "42", "tag": "format"}
    data = stage.export({"dev_math": [item], "dev_instructions": [item]})
    assert data["pilot_math"] == data["dev_math"] == [{"index": 42, "prompt": [1, 2, 3]}]


def test_time_ratios_and_throughput_differ_with_output_lengths():
    # Three visible tokens in two ms vs two tokens in four ms. Stops are hidden.
    a, b = [result([1]), result([2, 3])], [result([1], 2), result([3], 2)]
    metrics = paired.relative([a[:1], a[1:]], [b[:1], b[1:]], marks=[(1, 1), (0, 1)])
    assert metrics["speedup"] == 3
    assert metrics["both_correct"]["requests"] == 1
    assert metrics["both_correct"]["speedup"] == 2
    assert metrics["wall_time_ratio"] == 2
    assert metrics["speedup_95"] == [3, 3]
    assert paired.exact(a, b)["identical_replies_and_stops"] == 1
    assert paired.exact(a[:1], [result([1], stop=151643)])["identical_replies_and_stops"] == 0


def test_diagnostics_keep_all_requests_in_primary_estimate():
    rows = [result([0] * 12), result([3], stop=None), result([2])]
    report = paired.relative([rows], [rows])
    assert report["requests"] == 3
    assert report["neither_repeated"]["requests"] == 2
    assert report["both_stopped_without_repetition"]["requests"] == 1
    task = paired.grade([[0, 1, 1]], [[1, 0, 1]])
    assert task["gained"] == task["lost"] == 1
    assert task["percentage_points"] == 0


def test_averaging_checks_each_reply_and_stop():
    a = [[result([1], 4)], [result([1], 2)]]
    assert protocol.average(a) == [result([1], 3)]
    for alt in (result([1], stop=151643), result([2])):
        with pytest.raises(ValueError, match="output changed"):
            protocol.average([*a, [alt]])


def test_pass_budget_uses_visible_tokens_and_averages_ttft():
    # Three visible IDs and a stop. The first decision belongs to prefill.
    row = dict(result([1, 2, 3], 12), ttft_ms=4, block_lengths=[2, 1], lookup_rounds=[True, False])
    rows = protocol.average([[row], [dict(row, ttft_ms=2, total_ms=10)]])
    budget = paired.decode_budget(rows, 500)
    assert budget["decisions_per_pass"] == 1.5
    assert budget["accepted_per_pass"] == 0.5
    assert budget["draft_pass_lengths"] == {1: 1}
    assert budget["accepted_per_draft_pass"] == 0
    assert budget["ttft_fraction"] == 3 / 11
    assert budget["tokens_s_without_ttft"] == 375
    assert budget["mean_ttft_ms"] == 3
    assert budget["pass_ms"] == 4
    assert budget["goal_pass_ms_at_current_acceptance"] == 1.5
    assert budget["goal_mean_ttft_ms_at_current_decode"] is None
    assert paired.decode_budget(rows, 300)["goal_mean_ttft_ms_at_current_decode"] == 2.0
    assert budget["goal_decisions_per_pass_at_current_time"] == 4
    assert paired.decode_budget(rows, 1000)["goal_pass_ms_at_current_acceptance"] is None
    assert paired.decode_budget([result([1])], 500) is None
    with pytest.raises(ValueError, match="path changed"):
        protocol.average([[row], [dict(row, block_lengths=[1, 2])]])


def test_rival_counters_sum_scalar_labels_and_ignore_position_vectors():
    model = SimpleNamespace(
        get_metrics=lambda: [
            SimpleNamespace(name="vllm:spec_decode_num_drafts", value=8),
            SimpleNamespace(name="vllm:spec_decode_num_drafts", value=9),
            SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens", value=23),
            SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens_per_pos", values=[16, 7]),
            SimpleNamespace(name="vllm:some_other_counter", value=112),
        ]
    )
    assert rival_counts.counters(model) == {"drafts": 17, "accepted_tokens": 23}


def test_raw_ids_and_stops_match_between_protocols(tmp_path):
    prompts = [{"index": 42, "prompt": [1, 2]}]
    rows = rival.measure(prompts, 512, lambda p, n: ([3, 151645], {"cached_tokens": 0}))
    batch = {"input_sha": digest(prompts), "limit": 512}
    protocol.validate(batch, "math", prompts, rows)
    assert protocol.sequence(rows[0]) == [3, 151645]
    for changes in (
        {"cached_tokens": 1},
        {"terminal_id": None},
        {"total_ms": float("inf")},
        {"index": 1},
    ):
        with pytest.raises(ValueError):
            protocol.validate(batch, "math", prompts, [{**rows[0], **changes}])
    path = tmp_path / "trial.json"
    path.write_text(
        json.dumps(
            {
                "environment": {"model_revision": rival.REQUEST["revision"]},
                "policies": {"compact": {}},
                "groups": {"math": {**batch, "rows": {"compact": rows}}},
            }
        )
    )
    inputs = {"math": prompts}
    assert protocol.collect("compact", [path], inputs)[0] == {"math": rows}
    with pytest.raises(ValueError, match="duplicated"):
        protocol.collect("compact", [path, path], inputs)
    with pytest.raises(ValueError, match="input"):
        protocol.collect("compact", [path], {"math": [dict(prompts[0], prompt=[3])]})


def test_transfer_uses_only_complete_unique_first_turns_in_context():
    from benchmarks.nvfp4.comparison.transfer import select

    items = [
        {"category": "qa", "turns": [first, "unused"]}
        for first in ["a", "a", "... FULL BENCHMARK DATA ...", "b", "c" * 640, "d" * 641]
    ]
    rows, skipped = select(items, lambda x: list(x.encode()), {(ord("b"),)})
    assert skipped == {"duplicate": 2, "too_long": 1, "withheld": 1}
    assert [r["index"] for r in rows] == [0, 4]
    assert rows[0] == {"index": 0, "prompt": [97], "category": "qa"}
    assert len(rows[1]["prompt"]) == 640


def test_capped_speed_keeps_early_stops_and_reports_equal_length_subset():
    from benchmarks.nvfp4.comparison.limits import compare

    a = [[result([1, 2], 2, stop=None), result([3], 1)]]
    b = [[result([1, 2], 5, stop=None), result([3, 4], 2, stop=None)]]
    report = compare(a, b, 2)
    assert report["comparison"]["requests"] == 2
    assert report["both_at_limit"]["requests"] == 1
    assert report["both_at_limit"]["speedup"] == 2.5
    assert report["candidate"]["visible_tokens"] == 3


def test_monitor_separates_live_throttle_flags_from_memory_activity():
    from benchmarks.nvfp4.comparison.monitor import parse

    rows = [
        "65, 2540, 14000, 490, 575, 95, 78, 28000, Active, Not Active, Not Active",
        "67, 2500, 14000, 560, 575, 98, 81, 28000, Not Active, Not Active, Not Active",
    ]
    result = parse(rows)
    assert result["samples"] == 2
    assert result["power_cap_samples"] == 1
    assert result["hardware_thermal_samples"] == 0
    assert result["graphics_mhz"]["median"] == 2520
    assert result["memory_active_percent"]["min"] == 78
    with pytest.raises(ValueError):
        parse([rows[0].replace("Active", "N/A")])
    with pytest.raises(ValueError):
        parse(["65, 2500"])


def test_replay_uses_absolute_position_and_counts_only_drafted_passes():
    import torch

    from benchmarks.nvfp4.forced import decisions, summarize

    target = torch.tensor([0, 0, 0, 11, 12, 13, 14, 15])
    depths = torch.tensor([0, 1, 1, 2])
    chosen = decisions(target, torch.arange(3, 7), depths)
    assert chosen.tolist() == [12, 13, 13, 14]
    row = {
        "total_ms": 10.0,
        "ttft_ms": 2.0,
        "block_lengths": [5, 3],
        "lookup_rounds": [True, False],
        "terminal_id": 151645,
        "output_ids": list(range(8)),
    }
    result = summarize([row])
    assert result["decisions_per_pass"] == 4
    assert result["accepted_per_draft_pass"] == 2
    assert result["mean_pass_ms_with_override"] == 4

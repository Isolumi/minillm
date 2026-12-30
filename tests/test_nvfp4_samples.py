import json

import pytest

from benchmarks.nvfp4.comparison.audit import audit
from benchmarks.nvfp4.comparison.paired import fastest
from benchmarks.nvfp4.comparison.samples import compare, export


def fixture():
    groups = {"fresh_instructions": 1, "fresh_math": 2, "extra_math": 3}
    plan = {
        "candidate": "local",
        "families": {"first": "a", "second": "b"},
        "protocol": {"held_out_timing": list(groups)[:2]},
    }
    inputs = {
        k: [{"index": i, "expected": "secret", "prompt": [12345, 12345]} for i in range(n)]
        for k, n in groups.items()
    }
    outputs, scores = {}, {}
    for name, times in {"local": [2, 8], "a": [2, 12], "b": [4, 10], "reference": [1, 1]}.items():
        outputs[name], scores[name] = {}, {}
        for k, n in groups.items():
            rows = []
            for i in range(n):
                rows.append(
                    {
                        "index": i,
                        "output_ids": [98765] * n,
                        "terminal_id": 151643 if i and name in ("a", "b") else 151645,
                        "total_ms": times[n > 1],
                        "ttft_ms": 0.5,
                        "block_lengths": [n],
                    }
                )
            outputs[name][k], scores[name][k] = rows, [1] * n
    return plan, inputs, outputs, scores


def test_columns_hide_content_compare_stops_and_exclude_extra_math_from_timing():
    data = export(*fixture())
    assert all(key not in json.dumps(data) for key in ("secret", "12345", "98765", "151645"))
    replies = data["groups"]["fresh_math"]["by_family"]
    assert replies["minillm"]["answer"] == [0, 0]
    assert replies["first"]["answer"] == replies["second"]["answer"] == [0, 1]
    assert "wall_ms" not in data["groups"]["extra_math"]["by_family"]["first"]
    both = compare(data)
    assert both["rates"]["minillm"]["tokens_s"] == pytest.approx(5000 / 18)
    assert both["rates"]["minillm"]["correct_s"] == pytest.approx(3000 / 18)
    assert both["comparison"]["tokens_s"]["ratio"] == pytest.approx(24 / 18)
    assert compare(data, 1)["comparison"]["tokens_s"]["fastest"] == "first"
    assert compare(data, 0)["comparison"]["tokens_s"]["fastest"] == "second"
    with pytest.raises(ValueError):
        compare(data, 1.01)


def test_sample_order_must_match():
    plan, prompts, outputs, scores = fixture()
    outputs["b"]["extra_math"].reverse()
    with pytest.raises(ValueError, match="Mismatched"):
        export(plan, prompts, outputs, scores)


def test_public_columns_recover_the_race_with_a_changing_leader_and_a_cap_hit():
    plan, prompts, outputs, scores = fixture()
    outputs["b"]["fresh_math"][0]["total_ms"] = 19
    capped = outputs["local"]["fresh_math"][1]
    capped.update(terminal_id=None, block_lengths=[1])
    outputs["local"]["extra_math"][0]["output_ids"][0] += 1
    scores["local"]["extra_math"][0] = 0
    samples = export(plan, prompts, outputs, scores)
    result = audit(samples)

    def batch(name):
        return [outputs[name][k] for k in samples["timed"]]

    raw = fastest(batch("local"), {"first": batch("a"), "second": batch("b")})
    assert len(raw["draws_won"]) == 2
    speed = result["comparison"]["tokens_s"]
    assert speed["ratio"] == pytest.approx(raw["speedup"])
    assert speed["ratio_95"] == pytest.approx(raw["speedup_95_reselecting_fastest"])
    assert result["decode_95"]["slack_us_per_pass_at_2x"] == pytest.approx(
        raw["twice_fastest"]["slack_us_per_pass_95"]
    )
    math = result["quality"]["math"]["minillm"]
    assert math["lost"] == 1 and math["requests"] == 5 and math["exact_with_stop"] == 3
    only_instructions = audit(samples, 1)
    assert only_instructions["comparison"]["tokens_s"]["ratio_95"] == pytest.approx([1, 1])
    assert only_instructions["quality"] == result["quality"]

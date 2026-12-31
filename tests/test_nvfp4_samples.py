import json
from itertools import product

import numpy as np
import pytest

from benchmarks.nvfp4.comparison.audit import audit, best_rate, exact_budget
from benchmarks.nvfp4.comparison.mix import minimum, worst_mixes
from benchmarks.nvfp4.comparison.mix import product as mix_product
from benchmarks.nvfp4.comparison.paired import fastest
from benchmarks.nvfp4.comparison.samples import compare, export


@pytest.mark.parametrize("goal", [10, 500, 1000, 1250, 2000, 100_000])
def test_exact_budget_matches_exhaustive_request_routing(goal):
    visible = np.array([[1, 3, 8, 7], [2, 3, 8, 8], [1, 5, 9, 6]])
    ms = np.array([[20, 30, 40, 50], [1, 2, 3, 4], [1, 3, 5, 6]])
    # Matching lengths alone are insufficient. A different stop can still
    # make an otherwise matching answer ineligible.
    exact = np.array([[True] * 4, [False, True, False, False], [True, False, False, False]])
    possible = []
    for policies in product(range(3), repeat=4):
        picked = np.array(policies), np.arange(4)
        rate = 1000 * visible[picked].sum() / ms[picked].sum()
        possible.append((int(exact[picked].sum()), rate))
    actual = exact_budget(visible, ms, exact, goal)
    assert actual["max_exact_with_stop"] == max(
        (n for n, rate in possible if rate >= goal), default=None
    )
    assert actual["fastest_all_exact_tokens_s"] == max(r for n, r in possible if n == 4)


def test_exact_budget_rejects_length_changes_on_equal_replies():
    with pytest.raises(ValueError, match="reference matches"):
        exact_budget([[3], [2]], [[4], [1]], [[True], [True]], 10)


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


def test_combining_two_individually_twofold_speedups_can_miss_the_goal():
    samples = export(*fixture())
    for key, scale in zip(samples["timed"], [3, 1], strict=True):
        g = samples["groups"][key]
        for family, count, ms in (
            ("minillm", scale, 1),
            ("first", scale**2, 2 * scale),
            ("second", 1, 3),
        ):
            g["by_family"][family].update(
                visible=[count] * g["requests"], wall_ms=[ms] * g["requests"]
            )
    for share in [0, 1]:
        assert compare(samples, share)["comparison"]["tokens_s"]["ratio"] == 2
    # 2 * (1 + 2x)^2 / (1 + 8x) reaches its minimum at x = 1/4.
    stress = worst_mixes(samples)
    assert stress["speedup"]["rival"] == "first"
    assert stress["speedup"]["instruction_fraction"] == pytest.approx(0.25)
    assert stress["speedup"]["minimum"] == pytest.approx(1.5)
    assert stress["speedup"]["minimum_95"] == pytest.approx([1.5, 1.5])
    assert stress["slack_us_per_pass_at_2x"]["minimum"] == pytest.approx(-250)


def test_minimum_speed_and_pass_slack_agree_with_dense_search():
    rng = np.random.default_rng(5090)
    tokens, rival_tokens, ms, rival_ms, passes = rng.uniform(0.1, 10, size=(5, 2, 64))
    allowed = mix_product(tokens, rival_ms)
    paid = mix_product(ms, rival_tokens)
    cost = mix_product(passes, rival_tokens)
    x = np.linspace(0, 1, 20001)
    basis = np.column_stack([(1 - x) ** 2, x * (1 - x), x**2])
    for num, den in [(allowed, paid), (allowed / 2 - paid, cost)]:
        value, share = minimum(num, den)
        grid = ((basis @ num) / (basis @ den)).min(axis=0)
        assert np.all(value <= grid + 1e-10)
        assert np.allclose(value, grid, rtol=1e-6, atol=1e-6)
        assert np.all((0 <= share) & (share <= 1))
    with pytest.raises(ValueError, match="positive"):
        minimum(allowed, np.zeros_like(allowed))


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
    # A takes 2 ms for the instruction. For math, prefer A's 12 ms to
    # B's 19 ms and B's 10 ms to A's 12 ms if the answers are known.
    ceiling = result["hindsight"]
    assert ceiling["per_request"]["tokens_s"]["rival_ceiling"] == pytest.approx(5000 / 24)
    assert ceiling["per_workload"]["tokens_s"]["rival_ceiling"] == pytest.approx(5000 / 26)
    assert only_instructions["hindsight"]["per_request"]["tokens_s"]["ratio"] == pytest.approx(1)


def test_rate_bound_optimizes_the_ratio_of_sums_when_lengths_change():
    count = np.array([[50, 1], [48, 67], [3, 4], [0, 0]])
    ms = np.array([[100, 3], [20, 22], [10, 26], [5, 3]])
    i = np.arange(len(ms))
    brute = max(
        1000 * count[i, j].sum() / ms[i, j].sum() for j in product(range(2), repeat=len(ms))
    )
    assert best_rate(count, ms) == pytest.approx(brute)
    by_row = (count / ms).argmax(axis=1)
    assert brute > 1000 * count[i, by_row].sum() / ms[i, by_row].sum()
    assert best_rate(count * 0, ms) == 0
    with pytest.raises(ValueError, match="durations"):
        best_rate(count, ms * 0)

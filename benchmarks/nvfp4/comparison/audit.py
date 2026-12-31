"""Recompute the fresh speed intervals, pass budget and grades from the public columns."""

import argparse
import json
from pathlib import Path

import numpy as np

from .paired import grade, interval, resample
from .samples import compare


def best_rate(count, ms):
    """Upper bound if we can choose one rival per row after seeing every response."""
    if (
        count.ndim != 2
        or not count.size
        or count.shape != ms.shape
        or not (np.isfinite(count).all() and np.isfinite(ms).all())
        or (count < 0).any()
        or (ms <= 0).any()
    ):
        raise ValueError("Expected aligned nonnegative counts and positive durations")
    # A rate r is attainable iff sum_i max_j(count_ij - r * ms_ij) >= 0.
    # Dinkelbach's update uses the *total* count and duration of the best
    # assignment at r. Maximizing the rate in each row would bias the total.
    rate = 0.0
    for _ in range(100):
        choice = np.arange(len(count)), (count - rate * ms).argmax(axis=1)
        new = float(count[choice].sum() / ms[choice].sum())
        if new <= rate:
            return 1000 * rate
        rate = new
    raise RuntimeError("Rate search did not converge")


def hindsight(samples, weights, rates):
    """Stress the fixed-engine comparison with two zero-cost switching scenarios."""
    families = [k for k in rates if k not in ("minillm", "reference")]
    rows = []
    for key, share in zip(samples["timed"], weights, strict=True):
        if share:
            data = samples["groups"][key]
            # One row per request, with each engine's *own* count, grade and time.
            fields = ("visible", "passed", "wall_ms")
            tables = [np.column_stack([data["by_family"][k][s] for s in fields]) for k in families]
            rows.append(np.stack(tables, axis=1) * (share / data["requests"]))
    result = {}
    for name, cases in (
        ("per_workload", np.stack([table.sum(axis=0) for table in rows])),
        ("per_request", np.concatenate(rows)),
    ):
        result[name] = {}
        for i, metric in enumerate(("tokens_s", "correct_s")):
            ceiling = best_rate(cases[:, :, i], cases[:, :, 2])
            result[name][metric] = {
                "rival_ceiling": ceiling,
                "ratio": rates["minillm"][metric] / ceiling if ceiling else None,
            }
    return result


def exact_budget(visible, wall_ms, exact, target):
    """Best whole-reply agreement at a fixed aggregate rate, given perfect hindsight.

    Rows are complete decoder options. Columns are paired requests. The
    first row is the reference. Assume one free choice per request, before
    generation, with the output and runtime of each choice already known.
    """
    visible, wall_ms, exact = map(np.asarray, (visible, wall_ms, exact))
    if (
        visible.ndim != 2
        or not visible.size
        or visible.shape != wall_ms.shape
        or visible.shape != exact.shape
        or exact.dtype != np.bool_
        or not exact[0].all()
        or not np.isfinite(visible).all()
        or not np.isfinite(wall_ms).all()
        or (visible < 0).any()
        or (wall_ms <= 0).any()
        or ((visible != visible[0]) & exact).any()
        or not np.isfinite(target)
        or target <= 0
    ):
        raise ValueError("Expected aligned timings, reference matches and a positive rate")
    # Sum of slack >= 0 is equivalent to aggregate tokens/s >= target.
    # Choosing an exact reply costs the slack we lose on that request.
    # Every match counts once, so taking the smallest costs first is optimal.
    slack = 1000.0 * visible / target - wall_ms
    best = slack.max(axis=0)
    matching = np.where(exact, slack, -np.inf).max(axis=0)
    costs = np.sort(best - matching)
    budget = best.sum()
    eps = np.finfo(float).eps * 16 * np.abs(wall_ms).sum()
    return {
        "requests": len(costs),
        "target_tokens_s": float(target),
        "max_exact_with_stop": (
            int((costs.cumsum() <= budget + eps).sum()) if budget >= -eps else None
        ),
        "fastest_all_exact_tokens_s": float(
            1000 * visible[0].sum() / np.where(exact, wall_ms, np.inf).min(axis=0).sum()
        ),
    }


def audit(samples, instructions=None):
    """Change the request mix for timing only. Keep the complete task denominators."""
    result = compare(samples, instructions)
    share = result["instruction_fraction"]
    timed = samples["timed"]
    groups = samples["groups"]
    # Preserve all strata even at shares 0 and 1 so requests line up in sensitivity runs.
    weights = (share, 1 - share)
    result["hindsight"] = hindsight(samples, weights, result["rates"])
    # This count applies to the original, unweighted request set. A custom
    # mixture changes the value of each match as well as its time budget.
    if instructions is None:
        leader = result["comparison"]["tokens_s"]["fastest"]
        target = 2 * result["rates"][leader]["tokens_s"]
        if target > 0:

            def choices(field):
                return np.array(
                    [
                        [x for key in timed for x in groups[key]["by_family"][name][field]]
                        for name in ("reference", "minillm")
                    ]
                )

            result["hindsight"]["fp16_or_minillm"] = exact_budget(
                choices("visible"), choices("wall_ms"), choices("answer") == 0, target
            )

    def draws(family, *fields):
        strata = []
        for key, share_of_requests in zip(timed, weights, strict=True):
            count = groups[key]["requests"]
            part = groups[key]["by_family"][family]
            rows = np.column_stack([part[k] for k in fields])
            if rows.shape != (count, len(fields)) or not np.isfinite(rows).all():
                raise ValueError("Invalid columns in the timed sample")
            strata.append(rows * (share_of_requests / count))
        return resample(strata).T

    tokens, correct, ms, first, passes, capped = draws(
        "minillm", "visible", "passed", "wall_ms", "first_ms", "passes", "capped"
    )
    rivals = [
        draws(family, "visible", "passed", "wall_ms")
        for family in samples["policies"]
        if family not in ("reference", "minillm")
    ]
    for i, (rate, count) in enumerate((("tokens_s", tokens), ("correct_s", correct))):
        fastest = np.maximum.reduce([r[i] / r[2] for r in rivals])
        result["comparison"][rate]["ratio_95"] = (
            interval((count / ms) / fastest) if np.all(fastest > 0) else None
        )
        if rate == "tokens_s" and np.all(fastest > 0) and np.all(passes > 0):
            # A capped reply has a prefill token and no stop token. Otherwise those cancel.
            result["decode_95"] = {
                "decisions_per_pass": interval((tokens - capped) / passes),
                "pass_ms": interval((ms - first) / passes),
                "slack_us_per_pass_at_2x": interval(1000 * (tokens / (2 * fastest) - ms) / passes),
            }

    def task(keys):
        parts = [groups[k]["by_family"] for k in keys]
        return {
            family: {
                **grade(
                    [part[family]["passed"] for part in parts],
                    [part["reference"]["passed"] for part in parts],
                ),
                "exact_with_stop": sum(part[family]["answer"].count(0) for part in parts),
            }
            for family in samples["policies"]
        }

    result["quality"] = {
        "instructions": task([timed[0]]),
        "math": task([timed[1], "extra_math"]),
    }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("samples", type=Path)
    cli.add_argument("--instructions", type=float, help="Fraction of timed requests from IFEval")
    args = cli.parse_args()
    data = audit(json.loads(args.samples.read_bytes()), args.instructions)
    print(json.dumps(data, indent=2, allow_nan=False))

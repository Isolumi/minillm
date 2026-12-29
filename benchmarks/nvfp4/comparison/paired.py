"""Throughput and task scores with paired, stratified whole-request resampling."""

from collections import Counter

import numpy as np

from .protocol import sequence


def repetitive(row):
    # Sensitivity check only. A correct reply may repeat a phrase.
    ids = row["output_ids"]
    grams = Counter(zip(*(ids[i:] for i in range(8))))
    return max(grams.values(), default=0) >= 5


def timing(rows):
    visible = sum(len(row["output_ids"]) for row in rows)
    seconds = sum(row["total_ms"] for row in rows) / 1000
    return {
        "requests": len(rows),
        "visible_tokens": visible,
        "seconds": seconds,
        "tokens_s": visible / seconds,
        "median_ms": float(np.median([x["total_ms"] for x in rows])),
        "p95_ms": float(np.percentile([x["total_ms"] for x in rows], 95)),
        "at_limit": sum(x["terminal_id"] is None for x in rows),
        "repetitive": sum(map(repetitive, rows)),
    }


def decode_budget(rows, goal_tokens_s):
    """Solve for one lever at a time, holding the measured replies and TTFT fixed."""
    if not all("block_lengths" in row for row in rows):
        return None
    passes = sum(len(row["block_lengths"]) for row in rows)
    if not passes:
        return None
    decisions = sum(sum(row["block_lengths"]) for row in rows)
    visible = sum(len(row["output_ids"]) for row in rows)
    ttft = sum(row["ttft_ms"] for row in rows)
    decode = sum(row["total_ms"] for row in rows) - ttft
    if decode <= 0 or goal_tokens_s <= 0:
        raise ValueError("Expected a positive decode duration and throughput goal")
    # The first decision is in TTFT. A sampled stop costs a decision but
    # contributes no visible token to the throughput numerator.
    budget = 1000 * visible / goal_tokens_s - ttft
    proposed = Counter(
        n
        for row in rows
        for n, copied in zip(row["block_lengths"], row["lookup_rounds"], strict=True)
        if not copied
    )
    return {
        "passes": passes,
        "copy_passes": sum(sum(row["lookup_rounds"]) for row in rows),
        "decisions": decisions,
        "decisions_per_pass": decisions / passes,
        "accepted_per_pass": (decisions - passes) / passes,
        "pass_ms": decode / passes,
        "mean_ttft_ms": ttft / len(rows),
        "ttft_fraction": ttft / (ttft + decode),
        "visible_tokens_per_request": visible / len(rows),
        "draft_pass_lengths": dict(sorted(proposed.items())),
        "accepted_per_draft_pass": (
            sum((n - 1) * count for n, count in proposed.items()) / proposed.total()
            if proposed
            else None
        ),
        "ttft_seconds": ttft / 1000,
        "decode_seconds": decode / 1000,
        "goal_tokens_s": goal_tokens_s,
        "goal_pass_ms_at_current_acceptance": budget / passes if budget > 0 else None,
        "goal_mean_ttft_ms_at_current_decode": (
            (1000 * visible / goal_tokens_s - decode) / len(rows)
            if 1000 * visible / goal_tokens_s > decode
            else None
        ),
        "goal_decisions_per_pass_at_current_time": (
            decisions / passes * decode / budget if budget > 0 else None
        ),
        "tokens_s_without_ttft": 1000 * visible / decode,
    }


def resample(strata):
    rng = np.random.default_rng(5090)
    draws = np.zeros((10000, len(strata[0][0])))
    for stratum in strata:
        values = np.array(stratum, dtype=np.float64)
        for start in range(0, len(draws), 500):
            indices = rng.integers(0, len(values), (500, len(values)))
            draws[start : start + 500] += values[indices].sum(1)
    return draws


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def relative(a, b, *, marks=None):
    n = sum(len(g) for g in a)
    matches = [(x, y) for g, h in zip(a, b, strict=True) for x, y in zip(g, h, strict=True)]

    def ratio(pairs):
        left, right = zip(*pairs, strict=True)
        l, r = timing(left), timing(right)
        return {
            "requests": len(pairs),
            "speedup": l["tokens_s"] / r["tokens_s"],
            "wall_time_ratio": r["seconds"] / l["seconds"],
            "faster_requests": sum(x["total_ms"] < y["total_ms"] for x, y in pairs),
        }

    result = ratio(matches)
    if n != result["requests"]:
        raise ValueError("Unmatched rows")
    for key, fn in {
        "both_stopped": lambda r: r["terminal_id"] is not None,
        "neither_repeated": lambda r: not repetitive(r),
        "both_stopped_without_repetition": lambda r: (
            r["terminal_id"] is not None and not repetitive(r)
        ),
    }.items():
        pairs = [(x, y) for x, y in matches if fn(x) and fn(y)]
        if pairs:
            result[key] = ratio(pairs)
    if marks is not None:
        # A sensitivity check on the same prompts. This is a selected
        # subset, so do not substitute it for the all-request estimate.
        correct = [p for p, (x, y) in zip(matches, marks, strict=True) if x and y]
        if correct:
            result["both_correct"] = ratio(correct)
    draws = resample(
        [
            [
                [len(x["output_ids"]), x["total_ms"], len(y["output_ids"]), y["total_ms"]]
                for x, y in zip(g, h, strict=True)
            ]
            for g, h in zip(a, b, strict=True)
        ]
    )
    ta, sa, tb, sb = draws.T
    result["speedup_95"] = interval((ta / sa) / (tb / sb))
    result["wall_time_ratio_95"] = interval(sb / sa)
    return result


def grade(scores, reference):
    differences = [
        [(u - v,) for u, v in zip(a, b, strict=True)]
        for a, b in zip(scores, reference, strict=True)
    ]
    delta = [d for group in differences for (d,) in group]
    trials = resample(differences)
    return {
        "requests": len(delta),
        "passed": sum(map(sum, scores)),
        "reference_passed": sum(map(sum, reference)),
        "lost": delta.count(-1),
        "gained": delta.count(1),
        "percentage_points": 100 * sum(delta) / len(delta),
        "percentage_points_95": interval(100 * trials[:, 0] / len(delta)),
    }


def exact(rows, reference):
    return {
        "requests": len(rows),
        "identical_replies_and_stops": sum(
            sequence(a) == sequence(b) for a, b in zip(rows, reference, strict=True)
        ),
    }

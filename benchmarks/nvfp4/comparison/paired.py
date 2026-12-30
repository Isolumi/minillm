"""Throughput and task scores with paired, stratified whole-request resampling."""

from collections import Counter
from statistics import median

import numpy as np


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


def early_misses(rows):
    """Separate the end of a reply from failures near the root of a draft tree."""
    accepted = [
        n - 1
        for row in rows
        for n, copied in zip(row["block_lengths"][:-1], row["lookup_rounds"][:-1], strict=True)
        if not copied
    ]
    if not accepted:
        return None
    return {
        "nonfinal_draft_passes": len(accepted),
        "none_accepted": accepted.count(0),
        "one_accepted": accepted.count(1),
        "median_accepted": median(accepted),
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
        "nonfinal": early_misses(rows),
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


def twice_budget(local, fastest_s, winners_s):
    """Hold observed replies and first-token times fixed in each paired draw."""
    if not all("block_lengths" in r and "ttft_ms" in r for g in local for r in g):
        return None
    strata = [
        [
            (
                len(r["output_ids"]),
                r["total_ms"],
                r["ttft_ms"],
                len(r["block_lengths"]),
                sum(r["block_lengths"]),
            )
            for r in g
        ]
        for g in local
    ]
    tokens, elapsed, first, passes, decisions = np.array([x for g in strata for x in g]).sum(0)
    if not passes:
        return None
    nt, total, prompt, steps, _ = resample(strata).T
    # Keep the draws paired with the fastest control even if it differs
    # from the overall leader. Positive slack is time we can afford to spend.
    target = 500 * tokens / fastest_s
    deadlines = 500 * nt / winners_s
    return {
        "target_tokens_s": 2 * fastest_s,
        "pass_ms": (elapsed - first) / passes,
        "decisions_per_pass": decisions / passes,
        "slack_us_per_pass": 1000 * (target - elapsed) / passes,
        "slack_us_per_pass_95": (
            interval(1000 * (deadlines - total) / steps) if np.all(steps > 0) else None
        ),
        "required_pass_ms": (target - first) / passes if target > first else None,
        "required_decisions_per_pass": (
            decisions / passes * (elapsed - first) / (target - first) if target > first else None
        ),
        "draws_exhausted_by_first_token": int(np.sum(deadlines <= prompt)),
    }


def fastest(local, controls, *, measure="tokens"):
    """Rerun the race in each paired draw. Keep each engine's own tokens and time."""
    if not controls:
        raise ValueError("Expected at least one complete benchmark control")
    if measure not in ("tokens", "correct"):
        raise ValueError("Expected a token or correct-answer rate")
    indexes = [[r["index"] for r in group] for group in local]

    def count(row):
        if measure == "tokens":
            return len(row["output_ids"])
        if row["passed"] not in (0, 1):
            raise ValueError("Expected binary task grades")
        return int(row["passed"])

    def rates(groups):
        if [[r["index"] for r in group] for group in groups] != indexes:
            raise ValueError("Mismatched requests in benchmark controls")
        strata = [[(count(r), r["total_ms"]) for r in group] for group in groups]
        tokens, ms = np.array([pair for group in strata for pair in group]).sum(axis=0)
        # resample resets the RNG for every engine, so the same request
        # indices are used across all contenders in each of the 10,000 draws.
        tokens_drawn, ms_drawn = resample(strata).T
        return float(1000 * tokens / ms), 1000 * tokens_drawn / ms_drawn

    own, samples = rates(local)
    speeds, draws = zip(*(rates(g) for g in controls.values()), strict=True)
    names = list(controls)
    winners = Counter(np.argmax(draws, axis=0))
    best = np.max(draws, axis=0)
    if np.any(best <= 0):
        raise ValueError(f"No {measure} in a bootstrap draw")
    result = {
        "competitors": dict(zip(names, speeds, strict=True)),
        "fastest": names[int(np.argmax(speeds))],
        "draws_won": {names[i]: n for i, n in winners.items()},
        f"candidate_{measure}_s": own,
        "speedup": own / max(speeds),
        "speedup_95_reselecting_fastest": interval(samples / best),
    }
    if measure == "tokens" and (budget := twice_budget(local, max(speeds), best)) is not None:
        result["twice_fastest"] = budget
    return result


def relative(a, b, *, marks=None):
    from .protocol import sequence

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
    identical = [(x, y) for x, y in matches if sequence(x) == sequence(y)]
    if identical:
        result["identical_replies_and_stops"] = ratio(identical)
    grades = None
    if marks is not None:
        grades = list(marks)
        # A sensitivity check on the same prompts. This is a selected
        # subset, so do not substitute it for the all-request estimate.
        correct = [p for p, (x, y) in zip(matches, grades, strict=True) if x and y]
        if correct:
            result["both_correct"] = ratio(correct)
    # A long low-quality reply may have high token throughput. Grade all
    # requests, including cap hits, and charge the time spent on failures.
    pairs = iter(grades) if grades is not None else None
    draws = resample(
        [
            [
                [
                    len(x["output_ids"]),
                    x["total_ms"],
                    len(y["output_ids"]),
                    y["total_ms"],
                    *(next(pairs) if pairs is not None else ()),
                ]
                for x, y in zip(g, h, strict=True)
            ]
            for g, h in zip(a, b, strict=True)
        ]
    )
    ta, sa, tb, sb = draws.T[:4]
    result["speedup_95"] = interval((ta / sa) / (tb / sb))
    result["wall_time_ratio_95"] = interval(sb / sa)
    if grades is not None:
        counts = [sum(column) for column in zip(*grades, strict=True)]
        left, right = [
            1000 * count / sum(row["total_ms"] for row in rows)
            for count, rows in zip(counts, zip(*matches, strict=True), strict=True)
        ]
        stats = result["correct_per_second"] = {
            "candidate": left,
            "baseline": right,
            "ratio": left / right if right else None,
        }
        ua, ub = draws.T[4:]
        if np.all(ub > 0):
            stats["ratio_95"] = interval((ua / sa) / (ub / sb))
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
    """Compare greedy paths, counting a stop as a decision but never as visible text."""
    from .protocol import sequence

    # Eligibility depends only on the reference. An early stop by a candidate
    # cannot remove a difficult request from its denominator.
    prefixes = {n: {"reference_reaches": 0, "identical": 0} for n in (1, 8, 32, 128)}
    identical = stop_only = 0
    for row, ref in zip(rows, reference, strict=True):
        candidate, expected = sequence(row), sequence(ref)
        if candidate == expected:
            identical += 1
        elif row["output_ids"] == ref["output_ids"]:
            stop_only += 1
        for n, counts in prefixes.items():
            if len(expected) >= n:
                counts["reference_reaches"] += 1
                counts["identical"] += candidate[:n] == expected[:n]
    return {
        "requests": len(rows),
        "identical_replies_and_stops": identical,
        "differ_only_in_stop": stop_only,
        "decision_prefixes": {str(n): counts for n, counts in prefixes.items()},
    }


def request_costs(reference, local, controls):
    """Look for shortfalls hidden by the aggregate throughput of long replies.

    Use the FP16 reference length to define the cohorts *once*, independently
    of all the competing engines. Costs always include the full requests,
    including calls with no visible output. The same competitor serves the
    entire cohort in each comparison.
    """
    batches = [local, *controls.values()]
    if not controls or not reference or any(
        len(rows) != len(reference)
        or any(x["index"] != y["index"] for x, y in zip(reference, rows, strict=True))
        for rows in batches
    ):
        raise ValueError("Expected the same ordered queries for every engine")

    def cohort(indices):
        def select(rows):
            return [rows[i] for i in indices]

        def rate(r):
            return len(r["output_ids"]) / r["total_ms"]

        rivals = {name: timing(select(rows))["tokens_s"] for name, rows in controls.items()}
        fastest = max(rivals, key=rivals.get)
        target = rivals[fastest]
        left, right = select(local), select(controls[fastest])
        a = timing(left)
        pairs = list(zip(left, right, strict=True))
        # Disclose zero-length cases rather than defining 0/0 as a win.
        ratios = [rate(x) / rate(y) for x, y in pairs if y["output_ids"]]
        budget = decode_budget(left, 2 * target) if target else None
        if budget:
            budget.pop("draft_pass_lengths")
        return {
            "requests": len(indices),
            "fastest": fastest,
            "candidate_tokens_s": a["tokens_s"],
            "fastest_tokens_s": target,
            "speedup": a["tokens_s"] / target if target else None,
            "wall_time_ratio": sum(y["total_ms"] for y in right) / (a["seconds"] * 1000),
            "faster_requests": sum(x["total_ms"] < y["total_ms"] for x, y in pairs),
            "per_request_rates": {
                "defined": len(ratios),
                "at_least_twice_as_fast": sum(r >= 2 for r in ratios),
                "p10_median_p90": np.percentile(ratios, [10, 50, 90]).tolist() if ratios else None,
            },
            "decode": budget,
        }

    result = {"all": cohort(range(len(reference)))}
    for lo, hi in ((0, 32), (32, 128), (128, 256), (256, 513)):
        ix = [i for i, r in enumerate(reference) if lo <= len(r["output_ids"]) < hi]
        if ix:
            result[f"ref_{lo}_{hi - 1}"] = cohort(ix)
    if sum(r["requests"] for key, r in result.items() if key != "all") != len(reference):
        raise ValueError("The comparison requires a 512-token output cap")
    return result

"""Price one extra accepted token using measured draft paths at every possible prefix.

A successful repair moves the next pass forward by one position. The new
starting point can give a shorter or longer suffix than the original one.
These are sensitivity estimates. No future information reaches the model.
"""

import math


def missed_edges(trace, ranks, depth, width):
    """A rank of zero means missing. None means there was no eligible miss."""
    result = []
    for i, ((path, copy), scores) in enumerate(zip(trace, ranks, strict=True)):
        n = copy or 1 + sum(slot < width for slot in path)
        if n < 1 or i + n > len(trace) or (not copy and n > depth + 1):
            raise ValueError("Invalid pass boundary")
        rank = None if copy or i + n == len(trace) or n > depth else scores[n - 1]
        result.append((n, rank))
    return result


def expected_passes(edges, eligible, probability):
    """Exact expectation for independent repairs, without rounding partial passes."""
    if not 0 <= probability <= 1:
        raise ValueError("Invalid probability")
    cost = [0.0] * (len(edges) + 1)
    for i in reversed(range(len(edges))):
        n, rank = edges[i]
        end = i + n
        cost[i] = 1 + cost[end]
        if rank is not None and eligible(n, rank):
            cost[i] += probability * (cost[end + 1] - cost[end])
    return cost[0]


def price(rows, edges):
    """Hold each reply, prefill time and per-request mean pass cost fixed."""
    paths = list(zip(rows, edges, strict=True))
    rules = {
        "zero_accepted": lambda n, rank: n == 1,
        "zero_or_one_accepted": lambda n, rank: n <= 2,
        "two_or_more_accepted": lambda n, rank: n > 2,
        "rank_1_to_4": lambda n, rank: 0 < rank <= 4,
        "outside_top_8": lambda n, rank: rank == 0 or rank > 8,
        "any_miss": lambda n, rank: True,
    }
    total = passes = visible = decisions = 0
    for row, path in paths:
        lengths = row["block_lengths"]
        i = 0
        for n in lengths:
            if i >= len(path) or path[i][0] != n:
                raise ValueError("Replay must match the recorded pass boundaries")
            i += n
        if i != len(path):
            raise ValueError("Replay did not reach the last decision")
        total += row["total_ms"]
        passes += len(lengths)
        decisions += len(path)
        visible += len(row["output_ids"])
    if not passes:
        return None
    scenarios = {}
    for key, eligible in rules.items():
        outcomes = []
        for probability in (0.25, 0.5, 1.0):
            count = saved = 0.0
            for row, path in paths:
                if path:
                    n = len(row["block_lengths"])
                    estimate = expected_passes(path, eligible, probability)
                    count += estimate
                    saved += (1 - estimate / n) * (row["total_ms"] - row["ttft_ms"])
            if not (0 < count <= decisions and math.isfinite(saved) and saved < total):
                raise ValueError("Invalid recovery estimate")
            outcomes.append(
                {
                    "probability": probability,
                    "expected_passes": count,
                    "decisions_per_pass": decisions / count,
                    "tokens_s": 1000 * visible / (total - saved),
                    "speedup": total / (total - saved),
                    "break_even_us_per_pass": 1000 * saved / count,
                }
            )
        scenarios[key] = outcomes
    return {
        "scope": (
            "Repair one more draft edge with the given probability at eligible misses. "
            "Replay the resulting future prefixes. Keep existing successes, prompt copies, "
            "depth limits, final decisions, prefill and mean pass time per request. "
            "The break-even cost charges every resulting pass. Scenarios overlap."
        ),
        "observed_passes": passes,
        "observed_tokens_s": 1000 * visible / total,
        "scenarios": scenarios,
    }

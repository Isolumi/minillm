"""Apply measured verifier costs to fixed and oracle width replays."""

from collections import Counter

import numpy as np

from .widths import WIDTHS


def curves(samples, size):
    """Linear interpolation with constant tails, solely for pricing a recorded trace."""
    knots = sorted((int(k), v["median_ms"]) for k, v in samples.items())
    if len(knots) < 2 or any(
        not np.isfinite(v[str(m)]) or v[str(m)] <= 0 for _, v in knots for m in WIDTHS
    ):
        raise ValueError("Expected positive verifier times at multiple prefix lengths")
    lengths = [n for n, _ in knots]
    return {
        m: np.interp(np.arange(size), lengths, [v[str(m)] for _, v in knots]).tolist()
        for m in WIDTHS
    }


def walk(trace, costs, policy):
    """Minimize remaining time. A real scheduler cannot see future matches."""
    remaining = [0.0] * (len(trace) + 1)
    choice = [None] * len(trace)
    for start in reversed(range(len(trace))):
        path, copy = trace[start]
        choices = (32,) if copy else policy
        entries = []
        for width in choices:
            end = start + (copy or 1 + sum(slot < width for slot in path))
            entries.append((costs[width][start] + remaining[end], width, end))
        remaining[start], width, end = min(entries)
        choice[start] = (width, end)
    i = 0
    counts = Counter()
    while i < len(trace):
        width, i = choice[i]
        counts[width] += 1
    return remaining[0], counts


def model(samples, records, rows, prompts):
    """Anchor each request on its actual 32-wide time, including non-verifier costs."""
    if not (len(records) == len(rows) == len(prompts)):
        raise ValueError("Trace, requests and prompt lengths must match")
    table = curves(
        samples, max(len(trace) + n for (trace, _), n in zip(records, prompts, strict=True))
    )
    policies = {str(m): (m,) for m in WIDTHS}
    policies["oracle"] = WIDTHS
    duration = Counter()
    picks = {k: Counter() for k in policies}
    ttft = visible = 0
    for (trace, _), row, prefix in zip(records, rows, prompts, strict=True):
        ttft += row["ttft_ms"]
        visible += len(row["output_ids"])
        blocks = row["block_lengths"]
        if not blocks:
            if trace:
                raise ValueError("Missing verification passes")
            continue
        if sum(blocks) != len(trace):
            raise ValueError("Trace length mismatch")
        decode = row["total_ms"] - row["ttft_ms"]
        observed = np.cumsum([prefix, *blocks[:-1]])
        cost = sum(table[32][i] for i in observed)
        overhead = (decode - cost) / len(blocks)
        # Freeze draft, commit and synchronization time at the request mean.
        # A prompt-copy pass always uses the regular 32-row graph.
        times = {
            m: [v + overhead for v in t[prefix : prefix + len(trace)]] for m, t in table.items()
        }
        if min(min(v) for v in times.values()) <= 0:
            raise ValueError("Invalid extrapolated pass cost")
        for k, policy in policies.items():
            elapsed, count = walk(trace, times, policy)
            if k == "32" and (count[32] != len(blocks) or abs(elapsed - decode) > 1e-5):
                raise ValueError("Mismatched 32-wide replay")
            duration[k] += elapsed
            picks[k].update(count)
    return {
        k: {
            "width_counts": dict(sorted(picks[k].items())),
            "passes": picks[k].total(),
            "estimated_ms_per_pass": ms / picks[k].total(),
            "estimated_decode_time_change": ms / duration["32"] - 1,
            "estimated_tokens_s": 1000 * visible / (ms + ttft),
        }
        for k, ms in duration.items()
    }

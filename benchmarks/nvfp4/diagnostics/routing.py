"""Bound gains from switching between two drafts on the same target.

Only slot numbers and lengths enter this replay. Both drafts saw the same
prompt and reply prefixes, independently. Switching for free is optimistic.
"""

import argparse
import hashlib
import json
from collections import Counter
from itertools import chain
from pathlib import Path

from benchmarks.forktree.native import CONTEXT

from ..comparison.protocol import sequence
from .prices import curves

NAMES = ("quick4", "spine4")


def walk(trace, width):
    at = 0
    steps = []
    while at < len(trace):
        path, copy = trace[at]
        step = copy or 1 + sum(slot < width for slot in path)
        steps.append(step)
        at += step
    if at != len(trace):
        raise ValueError("Step crossed the end of the recorded stream")
    return steps


def choose(paths, costs, widths):
    """Minimum sum of pass costs. A selected tree commits its entire path."""
    n = len(paths[0])
    if any(len(trace) != n for trace in paths):
        raise ValueError("Mismatched prefix counts")
    remaining = [0.0] * (n + 1)
    action = [None] * n
    for i in reversed(range(n)):
        choices = []
        for k, trace in enumerate(paths):
            slots, copy = trace[i]
            if copy != paths[0][i][1]:
                raise ValueError("Prompt-copy path changed")
            for width in (32,) if copy else widths:
                end = i + (copy or 1 + sum(slot < width for slot in slots))
                if not i < end <= n or not costs[k][width][i] > 0:
                    raise ValueError("Invalid step length or cost")
                choices.append((costs[k][width][i] + remaining[end], k, width, end))
        best = min(choices)
        remaining[i] = best[0]
        action[i] = best[1:]
    counts = Counter()
    i = 0
    while i < n:
        k, width, i = action[i]
        counts[f"{NAMES[k]}_{width}"] += 1
    return remaining[0], counts


def study(records, table):
    """Use the per-request price model from prices.model, separately per draft."""
    counts = Counter()
    elapsed = Counter()
    picks = {"oracle_draft": Counter(), "oracle_joint": Counter()}
    for traces, rows, start in records:
        a, b = rows
        if a["index"] != b["index"] or sequence(a) != sequence(b):
            raise ValueError("The two drafters must have identical returned decisions")
        counts["requests"] += 1
        counts["visible"] += len(a["output_ids"])
        counts["decisions"] += len(sequence(a)) - 1
        elapsed["oracle_request"] += min(r["total_ms"] for r in rows)
        costs = []
        for key, trace, row in zip(NAMES, traces, rows, strict=True):
            if len(trace) + 1 != len(sequence(row)) or walk(trace, 32) != row["block_lengths"]:
                raise ValueError("Recorded 32-slot path changed")
            elapsed[key] += row["total_ms"]
            price = {}
            passes = len(row["block_lengths"])
            if passes:
                # Infer the non-verifier residual from the same request,
                # preserving the exact original timing when replayed at width 32.
                for width, t in table.items():
                    price[width] = t[start : start + len(trace)]
                i = 0
                value = 0.0
                for n in row["block_lengths"]:
                    value += price[32][i]
                    i += n
                extra = (row["total_ms"] - row["ttft_ms"] - value) / passes
                for values in price.values():
                    for j in range(len(values)):
                        values[j] += extra
            costs.append(price)
        # Hold first-token time fixed at the candidate's measured value.
        for key, widths in (("oracle_draft", (32,)), ("oracle_joint", tuple(table))):
            duration, chosen = choose(traces, costs, widths)
            elapsed[key] += b["ttft_ms"] + duration
            picks[key].update(chosen)
    return {
        "counts": dict(counts),
        "tokens_s": {k: counts["visible"] * 1000 / v for k, v in elapsed.items()},
        "oracle_picks": dict(picks),
        "oracle_decisions_per_pass": {k: counts["decisions"] / p.total() for k, p in picks.items()},
    }


def report(trial, trace_files, widths):
    src = trial.read_bytes()
    sha = hashlib.sha256(src).hexdigest()
    batches = json.loads(src)["groups"]
    sources = [json.loads(path.read_bytes()) for path in trace_files]
    if [p["policy"] for p in sources] != list(NAMES) or any(p["trial_sha"] != sha for p in sources):
        raise ValueError("Expected DSpark and DSpine traces for this trial in that order")
    table = curves(json.loads(widths.read_bytes())["samples"], CONTEXT)
    pairs = {}
    for g in ("instructions", "math"):
        a, b = (
            zip(source["traces"][g], batches[g]["rows"][source["policy"]], strict=True)
            for source in sources
        )
        lengths = sources[0]["prompt_lengths"][g]
        if lengths != sources[1]["prompt_lengths"][g]:
            raise ValueError("Prompt lengths changed")
        pairs[g] = [
            ([ta, tb], [ra, rb], n) for (ta, ra), (tb, rb), n in zip(a, b, lengths, strict=True)
        ]
    groups = {k: study(v, table) for k, v in pairs.items()}
    groups["mix"] = study(chain.from_iterable(pairs.values()), table)
    return {
        "trial_sha": sha,
        "widths_sha": hashlib.sha256(widths.read_bytes()).hexdigest(),
        "note": (
            "Only quick4 and spine4 are measured. All oracle estimates know the future. "
            "One chooses the faster measured draft per request. The others can switch "
            "drafts or both draft and verifier width per pass at no switching or extra KV cost. "
            "These costs use per-request residuals and interpolated verifier measurements."
        ),
        "groups": groups,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", required=True, type=Path)
    cli.add_argument("--widths", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("paths", nargs=2, type=Path)
    args = cli.parse_args()
    result = report(args.trial, args.paths, args.widths)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

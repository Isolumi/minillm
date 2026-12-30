"""Recompute the fresh speed intervals, pass budget and grades from the public columns."""

import argparse
import json
from pathlib import Path

import numpy as np

from .paired import grade, interval, resample
from .samples import compare


def audit(samples, instructions=None):
    """Change the request mix for timing only. Keep the complete task denominators."""
    result = compare(samples, instructions)
    share = result["instruction_fraction"]
    timed = samples["timed"]
    groups = samples["groups"]
    # Preserve all strata even at shares 0 and 1 so requests line up in sensitivity runs.
    weights = (share, 1 - share)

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

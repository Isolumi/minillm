"""Stress the 2x goal across every mixture of the two timed request types."""

import argparse
import json
from pathlib import Path

import numpy as np

from .paired import interval, resample


def product(left, right):
    """Coefficients of the product of two weighted means, in order (math, mixed, IFEval)."""
    a, b = left
    c, d = right
    return np.array([a * c, a * d + b * c, b * d])


def minimum(numerator, denominator):
    """Minimize a ratio of quadratics on [0, 1], including both endpoints.

    Each triple multiplies ((1-x)^2, x(1-x), x^2). With positive denominator
    coefficients the fraction is a weighted mean of three coefficient ratios.
    An interior minimum is possible only when the middle ratio is below both
    endpoints. Then the derivative changes sign exactly once in the interval.
    """
    if np.any(denominator <= 0) or not np.isfinite([numerator, denominator]).all():
        raise ValueError("Expected finite data and strictly positive denominator coefficients")
    a, b, c = numerator
    d, e, f = denominator
    edge = (c / f < a / d).astype(float)
    inner = b / e < np.minimum(a / d, c / f)
    if not np.any(inner):
        return np.minimum(a / d, c / f), edge
    # Drop the positive squared denominator from the derivative.
    first, middle, last = b * d - a * e, 2 * (c * d - a * f), c * e - b * f
    lo, hi = np.zeros_like(a), np.ones_like(a)
    for _ in range(40):
        x = (lo + hi) / 2
        slope = (first * (1 - x) + middle * x) * (1 - x) + last * x * x
        lo, hi = np.where(slope < 0, x, lo), np.where(slope < 0, hi, x)
    x = np.where(inner, (lo + hi) / 2, edge)
    basis = np.array([(1 - x) ** 2, (1 - x) * x, x**2])
    return (numerator * basis).sum(axis=0) / (denominator * basis).sum(axis=0), x


def means(samples, family):
    """Include the observed columns first, then paired draws with both strata retained."""
    fields = ["visible", "wall_ms"]
    if family == "minillm":
        fields.append("passes")
    parts = []
    for col, key in enumerate(reversed(samples["timed"])):
        group = samples["groups"][key]
        n = group["requests"]
        values = np.column_stack([group["by_family"][family][k] for k in fields])
        if values.shape != (n, len(fields)) or not n or np.any(values < 0):
            raise ValueError("Invalid request columns")
        block = np.zeros((n, 2, len(fields)))
        block[:, col] = values / n
        parts.append(block.reshape(n, -1))
    # Use the same draw order and random seed as the main analysis.
    observed = sum(p.sum(axis=0) for p in parts)
    draws = resample(parts[::-1])
    return np.vstack([observed, draws]).reshape(-1, 2, len(fields)).T


def worst_mixes(samples):
    """Optimize over a single fixed control for each mix, then over the mix itself."""
    names = [k for k in samples["policies"] if k not in ("minillm", "reference")]
    if not names or len(samples["timed"]) != 2:
        raise ValueError("Need two timed workloads and at least one rival")
    tokens, elapsed, passes = means(samples, "minillm")
    speeds, budgets = [], []
    for name in names:
        rival_tokens, rival_ms = means(samples, name)
        paid = product(elapsed, rival_tokens)
        allowed = product(tokens, rival_ms)
        speeds.append(minimum(allowed, paid))
        # If each measured pass cost h additional ms, the time would be
        # elapsed + h * passes. Solve for h at 2x, with reply lengths fixed.
        budgets.append(minimum(1000 * (allowed / 2 - paid), product(passes, rival_tokens)))

    def summarize(results):
        values, shares = np.stack(results, axis=1)
        winner = int(values[:, 0].argmin())
        return {
            "minimum": float(values[winner, 0]),
            "instruction_fraction": float(shares[winner, 0]),
            "rival": names[winner],
            "minimum_95": interval(values[:, 1:].min(axis=0)),
        }

    return {
        "scope": (
            "Vary the fraction of instructions from 0 to 1, preserving the within-task "
            "request distribution. Each engine keeps its own reply lengths and times. "
            "Minimize each metric separately, selecting the hardest mix and fastest "
            "fixed rival again in each of 10,000 paired resamples. Positive pass slack "
            "is spare time at 2x. Negative slack is the required saving."
        ),
        "speedup": summarize(speeds),
        "slack_us_per_pass_at_2x": summarize(budgets),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("samples", type=Path)
    args = cli.parse_args()
    print(json.dumps(worst_mixes(json.loads(args.samples.read_bytes())), indent=2, allow_nan=False))

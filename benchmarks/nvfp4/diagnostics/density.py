"""Estimate how much feed-forward traffic exact zeros could eliminate at batch one."""

import hashlib
import json
from pathlib import Path

import torch

from benchmarks.forktree.data import cases
from benchmarks.forktree.native import WIDTH

from ..benchmark import POLICIES, prepare_engine, spine_parser, variant
from ..comparison.protocol import sequence
from ..profile import PASSES, windows
from .layout import row_major


def nibbles(packed):
    return torch.stack((packed & 15, packed >> 4), dim=-1)


def entropy(histogram):
    mass = histogram.double()
    p = mass[mass > 0] / mass.sum()
    return -(p * p.log2()).sum().item()


def weight_summary(tensors):
    """Count exact zero weights and quartets already compatible with 2 of 4 sparsity."""
    codes = torch.zeros(16, dtype=torch.long)
    scales = torch.zeros(256, dtype=torch.long)
    valid = 0
    for bits, factors in tensors:
        values, scale = row_major(bits, factors)
        # Count code bit patterns separately, preserving both signs of zero.
        pairs = torch.bincount(values.flatten(), minlength=256).view(16, 16).cpu()
        codes += pairs.sum(0) + pairs.sum(1)
        scales += torch.bincount(factors.flatten(), minlength=256).cpu()
        zero = ((nibbles(values) & 7) == 0).view(-1, 16)
        zero |= scale.float().reshape(-1, 1) == 0
        valid += int((zero.view(-1, 4).sum(1) >= 2).sum())
    n = int(codes.sum())
    if n != 16 * int(scales.sum()) or scales[0] or scales[128]:
        raise ValueError("Expected one nonzero FP8 scale per 16 weights")
    return {
        "weights": n,
        "zero_weight_fraction": int(codes[0] + codes[8]) / n,
        "two_or_fewer_nonzero_per_four": valid / (n // 4),
        "bits_per_code_independent": entropy(codes),
        "bits_per_scale_independent": entropy(scales),
    }


def energy(bits, scales):
    """Squared E2M1 activations, omitting the common multiplier within a layer."""
    values, scale = row_major(bits, scales)
    squares = torch.tensor([0, 0.25, 1.0, 2.25, 4.0, 9.0, 16.0, 36.0], device=bits.device)
    return (
        squares[(nibbles(values) & 7).long()].view(*scale.shape, 16)
        * scale.float().square()[..., None]
    ).flatten(1)


def groups(x, width):
    """Each layer can choose its own lowest-energy contiguous groups."""
    total = x.view(x.size(0), -1, width).sum(dim=-1)
    cumulative = total.sort().values.cumsum(dim=-1)
    return {
        "exact_zero": (total == 0).float().mean(-1),
        "within_1pct_squared_norm": (cumulative <= cumulative[:, -1:] * 0.01).float().mean(-1),
    }


def density(blocks, mask):
    """Observe packed SwiGLU output after all target layers have completed."""
    parts = [torch.cat([b.down.x[i] for b in blocks], dim=0) for i in (0, 1)]
    squared = energy(*parts).reshape(len(blocks), WIDTH, -1)
    kept = [slot for slot in range(WIDTH) if mask & (1 << slot)]
    choices = {"root": squared[:, 0], "committed": squared[:, kept].sum(1), "all": squared.sum(1)}
    return {
        f"{rows}_{width}_{metric}": ratios
        for rows, weight in choices.items()
        for width in (1, 16, 64)
        for metric, ratios in groups(weight, width).items()
    }


def replay(p, case, row, start):
    prompt = case["prompt"]
    ids = [p.prefill(prompt)]
    p.search.reset(prompt, ids[0], 512)
    samples = []
    for j, n in enumerate(row["block_lengths"][: start + PASSES]):
        p.draft_graph.replay()
        p.target_graph.replay()
        result = p.search.result.tolist()
        mask = result[WIDTH + 2] & ((1 << WIDTH) - 1)
        if mask.bit_count() != n or result[0] != n or row["lookup_rounds"][j]:
            raise ValueError("Changed draft path or prompt copy in sample")
        ids.extend(result[1 : n + 1])
        if j >= start:
            samples.append(density(p.target_blocks, mask))
    if ids != sequence(row)[: len(ids)] or len(samples) != PASSES:
        raise ValueError("Different decisions in replay")
    return samples


@torch.inference_mode()
def run(args):
    src = args.trial.read_bytes()
    trial = json.loads(src)
    wrong_policy = trial["policies"].get(args.policy) != POLICIES[args.policy]
    if args.local or args.out.exists() or wrong_policy:
        raise ValueError("Expected a calibrated DSpine trial and a new output path")
    data = cases(args.fork, args.model)
    args.policies = [args.policy]
    base, weights = prepare_engine(args)
    try:
        p = variant(base, weights, args.policy, args.pctree)
        # Inspect the original scale bytes before any lossless recoding.
        counts = {
            key: weight_summary(getattr(b, key).w for b in base.target_blocks)
            for key in ("gate_up", "down")
        }
        observations = []
        for _, case, row, start, _, _ in windows(trial, data, args.policy):
            observations.extend(replay(p, case, row, start))
        ratios = {k: torch.stack([r[k] for r in observations]).double() for k in observations[0]}
        per_layer = {k: v.mean(0).tolist() for k, v in ratios.items()}
        mean = {k: v.mean().item() for k, v in ratios.items()}
    finally:
        base.close()
    result = {
        "policy": args.policy,
        "trial_sha": hashlib.sha256(src).hexdigest(),
        "scope": (
            "Each statistic averages across 36 layers and the same windows used by profile. "
            "The activation groups cover 1, 16 or 64 contiguous input channels of the down projection. "
            "Only the all row set corresponds to actual verification. Committed rows require future knowledge. "
            "A squared norm budget measures input energy only. It does not establish accuracy or speed. "
            "Entropy here describes the marginal code and scale distributions separately."
        ),
        "passes": len(observations),
        "weights": counts,
        "skippable_fraction": mean,
        "by_layer": per_layer,
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument("trial", type=Path)
    run(cli.parse_args())

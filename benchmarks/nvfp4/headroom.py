"""Replay the calibrated verifier's actual draft state with extra free tree slots."""

import hashlib
import json
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.native import WIDTH
from benchmarks.pctree.diagnostics.headroom import Probe, analyze, summarize

from .benchmark import POLICIES, configure, parser, prepare_engine
from .search import SHORTLIST, BucketSearch


class BucketProbe(Probe, BucketSearch):
    """Probe wraps BucketSearch.candidates to observe exactly the live shortlist."""


def perfect_stopping(trace):
    """Minimum passes if we could see the future and end any existing path early."""
    passes = [0] * (len(trace) + 1)
    for start in reversed(range(len(trace))):
        path, copy = trace[start]
        count = copy or 1 + sum(slot < WIDTH for slot in path)
        passes[start] = 1 + min(passes[start + 1 : start + count + 1])
    return passes[0]


def stats(entries):
    result = summarize(entries)
    lower = sum(perfect_stopping(trace) for trace, _ in entries)
    result["perfect_stopping_passes"] = lower
    result["perfect_stopping_decisions_per_pass"] = result["decisions"] / lower
    return result


@torch.inference_mode()
def audit(args):
    blob = args.trial.read_bytes()
    trial = json.loads(blob)
    policy = args.policy
    cfg = POLICIES[policy]
    if not (
        trial["policies"].get(policy) == cfg and cfg["branches"] == 31 and cfg["temperature"] == 1.4
    ):
        raise ValueError("Expected the timed 32-slot tree")
    args.policies = [policy]
    inputs = cases(args.fork, args.model)
    results = {}
    engine, weights = prepare_engine(args)
    try:
        configure(engine, policy)
        probe = BucketProbe(
            engine.products.lib,
            engine.bucket_planner,
            weights,
            engine.mapping,
            branches=cfg["branches"],
            temperature=cfg["temperature"],
        )
        probe.instrument(args.work, SHORTLIST)
        engine.capture(search=probe, ordered=True, fast_context=True)
        for g in MIX:
            batch = trial["groups"][g]
            if batch["input_sha"] != digest(inputs[g]):
                raise ValueError(f"Invalid {g} prompts")
            results[g] = []
            for case, row in zip(inputs[g], batch["rows"][policy], strict=True):
                if case["index"] != row["index"]:
                    raise ValueError("Request order changed")
                results[g].append(analyze(engine, case["prompt"], row, batch["limit"]))
            print(g, stats(results[g]), flush=True)
    finally:
        engine.close()
    results["mix"] = [entry for group in results.values() for entry in group]
    return {
        "policy": policy,
        "trial_sha": hashlib.sha256(blob).hexdigest(),
        "groups": {k: stats(v) for k, v in results.items()},
    }


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument(
        "--policy", choices=["both4", "stream4", "rank4", "tiled4", "bucket4"], default="both4"
    )
    cli.add_argument("trial", type=Path)
    args = cli.parse_args()
    args.out.write_text(json.dumps(audit(args), indent=2) + "\n")

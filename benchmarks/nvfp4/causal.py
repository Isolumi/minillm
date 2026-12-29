"""Recheck every generated ID with contiguous causal attention, without a tree or drafter."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import all_ids, predictions

from .benchmark import POLICIES, parser, prepare_engine


@torch.inference_mode()
def audit(args):
    args.policies = ["target4"]
    inputs = cases(args.fork, args.model, remaining=True)
    engine, _ = prepare_engine(args)
    report = []
    try:
        engine.target4 = True
        # predictions() writes a linear chain and advances the cache itself.
        engine.capture(ordered=False, fast_context=True)
        for path in args.files:
            data = path.read_bytes()
            trial = json.loads(data)
            if trial["policies"].get(args.policy) != POLICIES[args.policy]:
                raise ValueError(f"Missing or unexpected policy in {path}")
            groups = {}
            for name, batch in trial["groups"].items():
                if batch["input_sha"] != digest(inputs[name]):
                    raise ValueError(f"Changed inputs for {name}")
                counts = Counter()
                for case, row in zip(inputs[name], batch["rows"][args.policy], strict=True):
                    if case["index"] != row["index"]:
                        raise ValueError("Request order changed")
                    expected = all_ids(row)
                    actual = predictions(engine, case["prompt"], expected)
                    wrong = sum(a != b for a, b in zip(expected, actual, strict=True))
                    counts.update(requests=1, decisions=len(expected), mismatches=wrong)
                groups[name] = dict(counts)
                print(name, groups[name], flush=True)
            report.append(
                {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "groups": groups}
            )
    finally:
        engine.close()
    result = {"policy": args.policy, "checks": report}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if any(row["mismatches"] for check in report for row in check["groups"].values()):
        raise ValueError("Tree output disagrees with the contiguous verification path")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--policy", choices=["both4", "target4"], default="both4")
    cli.add_argument("files", nargs="+", type=Path)
    audit(cli.parse_args())

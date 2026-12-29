"""Compare the first token and all target and draft KV entries across prompt plans."""

import copy
import json

import torch

from benchmarks.forktree.benchmark import SUITES
from benchmarks.forktree.data import cases, digest

from .benchmark import POLICIES, configure, parser, prepare_engine


@torch.inference_mode()
def run(args):
    args.policies = [args.policy]
    data = cases(args.fork, args.model, remaining=args.fresh)
    p, _ = prepare_engine(args, draft=False)
    try:
        baseline = copy.copy(p)
        configure(baseline, "fused4", draft=False)
        configure(p, args.policy, draft=False)
        results = {"policy": args.policy, "plans": len(p.plans.handles), "groups": {}}
        groups = (
            SUITES["fresh"] if args.fresh else (*SUITES["dev"], *SUITES["full"], *SUITES["reserve"])
        )
        for group in groups:
            rows = data[group]
            changed_cache = changed_first = 0
            total = 0
            for row in rows:
                prompt = row["prompt"]
                n = len(prompt)
                first = baseline.prefill(prompt)
                before = p.cache[:, :n].clone()
                # Poison before the second run to catch missing writes.
                p.cache[:, :n].fill_(0x7FFF)
                other = p.prefill(prompt)
                changed_first += int(first != other)
                changed_cache += int(not torch.equal(p.cache[:, :n], before))
                total += n
            result = {
                "requests": len(rows),
                "input_tokens": total,
                "input_sha": digest(rows),
                "changed_first": changed_first,
                "changed_cache": changed_cache,
            }
            results["groups"][group] = result
            print(group, result)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        if any(row["changed_cache"] for row in results["groups"].values()):
            raise ValueError("Prompt KV entries changed")
        if not p.reduced_first and any(row["changed_first"] for row in results["groups"].values()):
            raise ValueError("Dense first token changed")
    finally:
        p.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument(
        "--policy",
        default="planned4",
        choices=[k for k, c in POLICIES.items() if c.get("prompt_plans")],
    )
    cli.add_argument("--fresh", action="store_true")
    run(cli.parse_args())

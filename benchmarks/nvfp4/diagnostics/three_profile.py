"""Compare the GPU time per verifier pass with the same proposal model."""

import json
from pathlib import Path

import torch

from benchmarks.forktree.data import cases

from .. import benchmark as bm
from ..profile import sample
from . import three


@torch.inference_mode()
def run(args):
    if args.local or args.out.exists():
        raise ValueError("Use a fresh output path with the calibrated weights")
    trial = three.read_trial(args.trial, args.work, args.table)
    if trial["suite"] not in ("mix", "fresh") or "all" not in trial["policies"]:
        raise ValueError("Time the all-layer plan on mix or fresh before profiling it")
    fresh = trial["suite"] == "fresh"
    inputs = cases(args.fork, args.model, remaining=fresh)
    args.policies = [three.CONTROL]
    base, weights = bm.prepare_engine(args)
    try:
        blocks = three.load_blocks(base, args.work, table=args.table)
        original = bm.variant(base, weights, three.CONTROL, args.pctree)
        packed = three.select(original, blocks, "all")
        bm.capture_spine(packed, three.CONTROL)
        records = {}
        for name, graph in ((three.CONTROL, original), ("all", packed)):
            if trial["policies"].get(name) != three.settings(name, graph):
                raise ValueError("Changed precision, layer selection or MLP byte count")
            records[name] = sample(graph, trial, inputs, name, fresh=fresh)
    finally:
        base.close()
    report = {
        "scope": "Compare similar context lengths. A change to the model may select different prompts and branches.",
        "trial_sha": three.sha(args.trial),
        "suite": trial["suite"],
        "table": args.table.value,
        "policies": records,
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = bm.parser(__doc__)
    parser.add_argument("trial", type=Path)
    three.add_table_options(parser, default=three.Table.NARROW)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())

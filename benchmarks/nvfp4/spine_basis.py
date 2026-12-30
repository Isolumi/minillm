"""Fit a proposal shortlist for a 31-position DSpine on frozen development inputs."""

import hashlib
import json

import torch
from safetensors.torch import save_file

from benchmarks.forktree.data import cases, digest

from . import spine
from .benchmark import configure, parser, prepare_engine
from .calibration import SPLIT
from .draft_basis import Record
from .output import factors


@torch.inference_mode()
def fit(args):
    if args.out.exists() or args.local:
        raise ValueError("Use the calibrated target and a new basis file")
    # The full-width proposal projection is used only during fitting.
    args.policies = ["fused4"]
    base, _ = prepare_engine(args)
    try:
        p = spine.install(base, args.work, fit=True)
        configure(p, "spine4")
        p.capture(search=p.spine.search, ordered=True, fast_context=True)
        p.draft_graph = Record(p.draft_graph, p.spine.activations)
        inputs = cases(args.fork, args.model)
        signatures = {}
        for group, count in SPLIT.items():
            rows = inputs[group][:count]
            sequence = []
            for case in rows:
                ids, info = p.generate(case["prompt"], 512)
                sequence.append((case["index"], ids, info["block_lengths"]))
            signatures[group] = {
                "requests": len(rows),
                "input": digest(rows),
                "decisions": hashlib.sha256(
                    json.dumps(sequence, separators=(",", ":")).encode()
                ).hexdigest(),
            }
        hidden = torch.cat(p.draft_graph.snapshots)
        weights = p.head.index_select(0, p.mapping)
        a, b = factors(hidden, weights, spine.RANK)
        amax = 2 * (hidden.float() @ a).abs().amax()
        if not torch.isfinite(amax) or amax <= 0:
            raise ValueError("Invalid DSpine activation scale")
        save_file(
            {
                "project": a.bfloat16().cpu().contiguous(),
                "dual": b.half().cpu().contiguous(),
                "amax": amax.cpu(),
            },
            args.out,
            metadata={
                "blocks": str(len(p.draft_graph.snapshots)),
                "sources": json.dumps(signatures),
            },
        )
        print("fitted rows", len(hidden), "amax", amax.item(), signatures)
    finally:
        base.close()


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(args)

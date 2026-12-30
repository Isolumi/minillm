"""Measure live generation with the sender4 proposal and different Qwen verifiers.

Keep FP8 prefill and the first token fixed in the four interleaved runs. Run
the all-FP16 model separately so that the two sets of weights need not coexist.
"""

import copy
import hashlib
import json

import torch
import torch.nn.functional as F

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.native import WIDTH

from .. import first, spine
from ..benchmark import (
    POLICIES,
    parser,
    prepare_engine,
    source_sha,
    stream_draft,
    variant,
)
from ..comparison.protocol import sequence
from ..engine import Engine
from .fp16 import Half

PROPOSAL = "sender4"
CONDITIONS = {
    PROPOSAL: ("NVFP4", False),
    "dense4": ("NVFP4", True),
    "short8": ("FP8", False),
    "dense8": ("FP8", True),
}


class Crossed(Engine):
    exhaustive = False

    def _verify_scores(self, last):
        # This hook only runs on tree rows. The prompt always uses _score,
        # including lengths outside the captured prompt graphs.
        if self.exhaustive:
            return F.linear(last, self.head).argmax(-1)
        return self._score(last)


def mixed(base, weights, pctree):
    ref = variant(base, weights, PROPOSAL, pctree)
    runners = {PROPOSAL: ref}
    for key, (precision, exhaustive) in CONDITIONS.items():
        if key == PROPOSAL:
            continue
        p = copy.copy(ref)
        p.target4 = precision == "NVFP4"
        p.exhaustive = exhaustive
        p.capture(search=p.search, ordered=True, fast_context=True)
        runners[key] = p
    return runners


def full_precision(base, work):
    cfg = POLICIES[PROPOSAL]
    p = spine.install(base, work)
    p.first_draft = first.build(p.embedding, p.draft_blocks[0].qkv, p.dlayers[0].before)
    fitted = p.spine.corrected(p, work / "masks.safetensors", learn_masks=True)
    p.spine = fitted.fp8_bridge(p)
    p.spine.pooled = cfg["buckets"] == spine.POOLS
    p.cached_inputs = cfg["first_qkv"]
    p.fuse_draft = cfg["fuse_draft"]
    p.exclude_draft_stops = cfg["exclude_draft_stops"]
    p.draft4 = True
    stream_draft(p, cfg)
    search = spine.Tree(
        p,
        work,
        costs=cfg["tree_prices"],
        pair_bonus=cfg["pair_bonus"],
        parallel_prices=cfg["parallel_prices"],
    )
    p.capture(search=search, ordered=True, fast_context=True)
    return {"halfspine": p}


def settings(name):
    half = name == "halfspine"
    precision, dense = ("FP16", True) if half else CONDITIONS[name]
    return {
        "proposal": PROPOSAL,
        "verifier_rows": WIDTH,
        "prefill": "FP16" if half else "FP8",
        "first_token": "dense FP16" if half else "shortlist",
        "decode": precision,
        "decode_head": "dense FP16" if dense else "shortlist",
    }


def check_first(groups):
    for batch in groups.values():
        rows = batch["rows"]
        if set(rows) != set(CONDITIONS):
            raise ValueError("Incomplete set of mixed-precision controls")
        reference = [(r["index"], sequence(r)[0]) for r in rows[PROPOSAL]]
        for track in rows.values():
            if [(r["index"], sequence(r)[0]) for r in track] != reference:
                raise ValueError("Prompt order or first token changed")


@torch.inference_mode()
def run(args):
    if args.local:
        raise ValueError("These controls require the calibrated proposal")
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(5090)
    # draft4 only allocates draft weights. The full-precision path doesn't
    # need the FP8 checkpoint, NVFP4 verifier or approximate target head.
    args.policies = ["draft4" if args.half else PROPOSAL]
    base, weights = prepare_engine(args, engine=Half if args.half else Crossed)
    try:
        runs = full_precision(base, args.work) if args.half else mixed(base, weights, args.pctree)
        info = {
            "nvfp4_sha": source_sha(),
            "native_sha": hashlib.sha256((args.work / "nvfp4.so").read_bytes()).hexdigest(),
            "masks_sha": next(iter(runs.values())).spine.bridge_sha,
            "proposal_settings": POLICIES[PROPOSAL],
        }
        if not args.half:
            path = args.work / "calibration" / "manifest.json"
            info["calibration_sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
            info["basis_sha"] = runs[PROPOSAL].basis[2]
        evaluate(
            {name: p.generate for name, p in runs.items()},
            args.suite,
            cases(args.fork, args.model),
            args.offset,
            args.out,
            policies={name: settings(name) for name in runs},
            extra_metadata=info,
        )
        if not args.half:
            check_first(json.loads(args.out.read_bytes())["groups"])
        print("Peak memory in GiB", torch.cuda.max_memory_allocated() / 2**30)
    finally:
        base.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--half", action="store_true", help="Run the FP16 model separately")
    cli.add_argument("--suite", choices=("dev", "mix", "reserve"), default="mix")
    cli.add_argument("--offset", type=int, default=0)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

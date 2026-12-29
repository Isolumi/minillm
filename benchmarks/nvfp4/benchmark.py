"""Interleave FP8 and NVFP4 on the same DSpark trees and Qwen checkpoint."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import SUITES, evaluate
from benchmarks.forktree.data import WORK as FORK
from benchmarks.forktree.data import cases
from benchmarks.forktree.prepare import prepare as prepare_fork
from benchmarks.forktree.prepare import verify_target
from benchmarks.pctree.benchmark import SETTINGS, capture
from benchmarks.pctree.benchmark import source_sha as pctree_sha
from benchmarks.pctree.markov import install
from benchmarks.pctree.parallel import library as planner
from benchmarks.pctree.prepare import WORK as PCTREE
from benchmarks.pctree.prepare import prepare
from minillm.tokenizer import DEFAULT_MODEL

from .calibration import load_calibration
from .engine import Engine
from .matrix import library
from .search import BUCKETS, SHORTLIST, BucketSearch

HERE = Path(__file__).resolve().parent
WORK = Path("benchmarks/runs/nvfp4")
CONTROL = "compact"
# Only the decode projections vary. The two intermediate configurations
# separate target arithmetic from changes in draft acceptance.
MODES = {
    "compact": (False, False),
    "draft4": (False, True),
    "target4": (True, False),
    "both4": (True, True),
}
POLICIES = {
    name: {
        **SETTINGS[CONTROL],
        "target_nvfp4": target,
        "draft_nvfp4": draft,
        "calibrated": target,
        **({"shortlist": SHORTLIST, "buckets": BUCKETS} if draft else {}),
    }
    for name, (target, draft) in MODES.items()
}


def source_sha():
    h = hashlib.sha256()
    for path in sorted(HERE.iterdir()):
        if path.suffix in (".py", ".cu", ".sh") and path.name != "report.py":
            h.update(path.name.encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def prepare_engine(args):
    prepare_fork(args.fork, offline=True)
    path = prepare(args.pctree, offline=True)
    verify_target(args.model)
    lib = library(args.work)
    base = Engine(args.fork, args.model)
    try:
        p, weights = install(base, path)
        if any(MODES[name][0] for name in args.policies):
            p.pack_target(lib)
            if not args.local:
                load_calibration(args.work, p.target_blocks)
        if any(MODES[name][1] for name in args.policies):
            p.pack_draft(lib, path, weights)
            p.bucket_planner = planner(args.work, name="bucket.so", shortlist=SHORTLIST)
        return p, weights
    except Exception:
        base.close()
        raise


def variant(engine, weights, name, pctree):
    p = copy.copy(engine)
    p.target4, p.draft4 = MODES[name]
    if not p.draft4:
        return capture(None, p, weights, CONTROL, None, pctree)
    cfg = SETTINGS[CONTROL]
    search = BucketSearch(
        p.products.lib,
        p.bucket_planner,
        weights,
        p.mapping,
        branches=cfg["branches"],
        temperature=cfg["temperature"],
    )
    p.capture(search=search, ordered=True, fast_context=True)
    return p


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    if len(args.policies) != len(set(args.policies)):
        raise ValueError("Duplicate policy")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    p, weights = prepare_engine(args)
    try:
        runners = {name: variant(p, weights, name, args.pctree).generate for name in args.policies}
        policies = POLICIES
        extra = {}
        if any(MODES[k][1] for k in args.policies):
            extra["bucket_sha"] = hashlib.sha256((args.work / "bucket.so").read_bytes()).hexdigest()
        if args.local:
            policies = {k: dict(v, calibrated=False) for k, v in POLICIES.items()}
        elif any(MODES[k][0] for k in args.policies):
            manifest = args.work / "calibration" / "manifest.json"
            extra["calibration_sha"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        evaluate(
            runners,
            args.suite,
            cases(args.fork, args.model, remaining=args.suite == "fresh"),
            args.offset,
            args.out,
            policies=policies,
            extra_metadata={
                **extra,
                "pctree_sha": pctree_sha(),
                "nvfp4_sha": source_sha(),
                "native_sha": hashlib.sha256((args.work / "nvfp4.so").read_bytes()).hexdigest(),
            },
        )
    finally:
        p.close()


def parser(doc, *, output=True):
    cli = argparse.ArgumentParser(description=doc)
    cli.add_argument("--fork", type=Path, default=FORK)
    cli.add_argument("--pctree", type=Path, default=PCTREE)
    cli.add_argument("--work", type=Path, default=WORK)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    if output:
        cli.add_argument(
            "--local", action="store_true", help="Use uncalibrated weight scales (diagnostic only)"
        )
        cli.add_argument("--out", type=Path, required=True)
    return cli


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--suite", choices=tuple(SUITES), default="mix")
    cli.add_argument("--policies", nargs="+", choices=tuple(MODES), default=[CONTROL, "both4"])
    cli.add_argument("--offset", type=int, default=0)
    run(cli.parse_args())

"""Batch-one PCTree experiments. The existing ordered FP8 verifier is shared."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import POLICIES, SUITES, evaluate
from benchmarks.forktree.data import WORK as FORK_WORK
from benchmarks.forktree.data import cases
from benchmarks.forktree.engine import Prototype
from benchmarks.forktree.native import VOCAB, counts
from benchmarks.forktree.prepare import prepare as prepare_control
from benchmarks.forktree.prepare import verify_target
from minillm.tokenizer import DEFAULT_MODEL

from .markov import FullSearch, install
from .parallel import COMPACT, SHORTLIST, ParallelSearch, library, project
from .prepare import MODEL, REVISION, WORK, prepare

HERE = Path(__file__).resolve().parent
SETTINGS = {
    "hybrid": POLICIES["hybrid"],
    **{
        policy: {
            "draft": MODEL,
            "revision": REVISION,
            "ordered": True,
            "fast_context": True,
            "kind": policy,
            "branches": 1 if policy == "chain" else 4,
        }
        for policy in ["chain", "shared", "pctree"]
    },
}

for name, k, temp, size in [
    ("parallel", 4, 1.0, COMPACT),
    ("wide", 31, 1.4, VOCAB),
    ("compact", 31, 1.4, COMPACT),
]:
    SETTINGS[name] = {
        "draft": MODEL,
        "revision": REVISION,
        "ordered": True,
        "fast_context": True,
        "kind": "parallel",
        "branches": k,
        "temperature": temp,
        "rows": size,
        "shortlist": SHORTLIST,
    }


def capture(base, dspark, weights, name, tables, work):
    if name == "hybrid":
        p = copy.copy(base)
        cfg = POLICIES[name].copy()
        del cfg["device_search"]
        p.capture(tables=tables, **cfg)
    else:
        p = copy.copy(dspark)
        cfg = SETTINGS[name]
        if cfg["kind"] == "parallel":
            mapping = project(p, weights[0], cfg["rows"])
            search = ParallelSearch(
                p.products.lib,
                library(work),
                weights,
                mapping,
                branches=cfg["branches"],
                temperature=cfg["temperature"],
            )
        else:
            search = FullSearch(p.products.lib, weights, name)
        p.capture(search=search, ordered=True, fast_context=True)
    return p


def source_sha():
    h = hashlib.sha256()
    for path in sorted(HERE.iterdir()):
        if path.suffix in (".py", ".cu", ".sh") and path.name != "report.py":
            h.update(path.name.encode())
            h.update(path.read_bytes())
    return h.hexdigest()


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    if len(args.policies) != len(set(args.policies)):
        raise ValueError("Duplicate policy")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prepare_control(args.fork, offline=True)
    path = prepare(args.work, offline=True)
    verify_target(args.model)
    data = cases(args.fork, args.model, remaining=args.suite == "fresh")
    base = Prototype(args.fork, args.model)
    try:
        dspark, weights = install(base, path)
        tables = (
            counts(base.products.lib, args.fork, args.model) if "hybrid" in args.policies else None
        )
        runners = {}
        for name in args.policies:
            p = capture(base, dspark, weights, name, tables, args.work)
            runners[name] = p.generate
        evaluate(
            runners,
            args.suite,
            data,
            args.offset,
            args.out,
            policies=SETTINGS,
            extra_metadata={"pctree_sha": source_sha()},
        )
    finally:
        base.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fork", type=Path, default=FORK_WORK)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--suite", choices=tuple(SUITES), default="mix")
    parser.add_argument("--policies", nargs="+", choices=tuple(SETTINGS), default=list(SETTINGS))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())

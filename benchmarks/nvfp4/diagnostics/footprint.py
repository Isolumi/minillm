"""Measure a single-role engine with unused control matrices released before capture."""

import gc
import hashlib
import json
import time
from pathlib import Path

import torch

from benchmarks.forktree.data import cases
from benchmarks.forktree.engine import REQUEST

from ..benchmark import POLICIES, capture_spine, configure, prepare_engine, spine_parser
from ..comparison.protocol import sequence, validate


def mark():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return {
        "live_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_live_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "device_free_bytes": free,
        "device_total_bytes": total,
    }


def shrink(p):
    # Only a fitted DSpine model with the reduced target output path
    # and a tiled prompt path can run without the control weights.
    if not (p.tiled and p.spine is not None and p.basis and p.target4 and p.draft4 and p.deferred):
        raise ValueError("Expected the fitted DSpine configuration")
    # The scoring path consults head4.lib. Its full-weight projection
    # is unreachable once the reduced basis is installed.
    p.head4 = p.basis[1]
    p.draft_head4 = p.dhead = p.cross = None
    for layer in p.dlayers:
        layer.qkv = layer.out = layer.gate_up = layer.down = None


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    args.policies = [args.policy]
    blob = args.trial.read_bytes()
    trial = json.loads(blob)
    if trial["policies"][args.policy] != POLICIES[args.policy] or args.local:
        raise ValueError("Wrong trial")
    data = cases(args.fork, args.model)
    saved = {}
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    base, weights = prepare_engine(args)
    torch.cuda.synchronize()
    prepared = time.perf_counter() - start
    p = base.depth
    try:
        saved["prepared"] = mark()
        del base, weights
        configure(p, args.policy)
        saved["single_draft"] = mark()
        shrink(p)
        saved["without_controls"] = mark()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        capture_spine(p, args.policy)
        torch.cuda.synchronize()
        captured = time.perf_counter() - start
        p.generate(REQUEST["ids"], 128)
        saved["captured"] = mark()
        torch.cuda.reset_peak_memory_stats()
        count = tokens = 0
        for g in ("instructions", "math"):
            batch = trial["groups"][g]
            rows = batch["rows"][args.policy]
            validate(batch, g, data[g], rows)
            for sample, row in zip(data[g], rows, strict=True):
                out, meta = p.generate(sample["prompt"], batch["limit"])
                if out != sequence(row) or any(
                    meta[k] != row[k] for k in ("block_lengths", "lookup_rounds")
                ):
                    raise ValueError("Different reply or acceptance path")
                count += 1
                tokens += len(out)
        saved["requests"] = mark()
        print({k: round(v["live_bytes"] / 2**30, 3) for k, v in saved.items()}, count, tokens)
        result = {
            "policy": args.policy,
            "trial_sha": hashlib.sha256(blob).hexdigest(),
            "scope": "Fresh Python process, prebuilt binaries, cached model files. Allocator snapshots follow collection and empty_cache. Reset PyTorch peaks before preparation, graph capture, and request replay. Times exclude process startup, data loading and the memory snapshots.",
            "prepare_seconds": prepared,
            "graph_capture_seconds": captured,
            "stages": saved,
            "matched_requests": count,
            "decisions": tokens,
            "kv_bytes": p.cache.nbytes,
            "kv_slots": p.cache.shape[1],
            "kv_bytes_per_slot": p.cache.nbytes // p.cache.shape[1],
        }
        with args.out.open("x") as dest:
            json.dump(result, dest, indent=2, allow_nan=False)
            dest.write("\n")
    finally:
        p.close()


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument("trial", type=Path)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

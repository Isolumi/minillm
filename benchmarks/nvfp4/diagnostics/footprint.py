"""Measure a single-role engine with unused control matrices released before capture."""

import copy
import gc
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch

from benchmarks.forktree.data import cases
from benchmarks.forktree.engine import REQUEST

from ..benchmark import POLICIES, capture_spine, configure, prepare_engine, spine_parser
from ..comparison.protocol import sequence, validate
from ..prefill import PromptGraphs, _prompt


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


def payback(seconds, total, timings):
    """The uncovered requests still count toward the running request total."""
    if seconds < 0 or not total or total < len(timings):
        raise ValueError("Invalid capture cost or request count")
    result = {"covered": len(timings), "requests": total}
    if not timings:
        return result
    for name, column in zip(
        ("ordinary", "fused", "captured"), zip(*timings, strict=True), strict=True
    ):
        result[name + "_mean_ms"] = statistics.fmean(column)
    for i, name in enumerate(("ordinary", "fused")):
        saves = [r[i] - r[2] for r in timings]
        average = sum(saves) / total
        result["vs_" + name] = {
            "faster": sum(t > 0 for t in saves),
            "mean_saved_ms_per_request": average,
            "requests_to_recover_capture": math.ceil(1000 * seconds / average)
            if average > 0
            else None,
        }
    return result


def prefill_trial(p, queries, seconds):
    """Compare capture with two eager paths after warmup, using the same inputs."""
    if p.prompt_graphs is None:
        return None
    plain = copy.copy(p)
    plain.prompt_graphs = None

    def fused(prompt):
        return _prompt(plain, torch.tensor([prompt], device="cuda"), fuse=True).item()

    calls = (plain.prefill, fused, p.prefill)
    timings = []
    for prompt, expected in queries:
        if len(prompt) not in p.prompt_graphs.by_length:
            continue
        if not timings:
            for call in calls:
                call(prompt)
        values = [[] for _ in calls]
        for turn in range(len(calls)):
            for j in range(len(calls)):
                i = (len(timings) + turn + j) % len(calls)
                torch.cuda.synchronize()
                start = time.perf_counter()
                token = calls[i](prompt)
                torch.cuda.synchronize()
                values[i].append((time.perf_counter() - start) * 1000)
                if token != expected:
                    raise ValueError("Different first token in the prompt replay")
        timings.append([statistics.median(v) for v in values])
    return {
        "scope": "Median of three rotated first-token calls per covered prompt with a warm model. Compare captured fusion to ordinary and fused eager prefill. Uncovered prompts use the ordinary path and contribute zero savings. The payback estimate holds this prompt mix and rate constant.",
        "graphs": len(p.prompt_graphs.by_length),
        **payback(seconds, len(queries), timings),
    }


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
    prompt_capture = 0.0
    graph_bytes = 0

    def timed_graphs(p, first, last):
        nonlocal prompt_capture, graph_bytes
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        graphs = PromptGraphs(p, first, last)
        torch.cuda.synchronize()
        prompt_capture = time.perf_counter() - start
        graph_bytes = torch.cuda.memory_allocated() - before
        return graphs

    p = base.depth
    try:
        saved["prepared"] = mark()
        del base, weights
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        configure(p, args.policy, graph_factory=timed_graphs)
        torch.cuda.synchronize()
        configured = time.perf_counter() - start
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
        queries = []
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
                queries.append((sample["prompt"], out[0]))
        saved["requests"] = mark()
        print({k: round(v["live_bytes"] / 2**30, 3) for k, v in saved.items()}, count, tokens)
        result = {
            "policy": args.policy,
            "trial_sha": hashlib.sha256(blob).hexdigest(),
            "scope": "Fresh Python process, prebuilt binaries, cached model files. Allocator snapshots follow collection and empty_cache. Reset PyTorch peaks before preparation, configuration, decode capture and request replay. Times exclude process startup, loading prompts, allocator snapshots and full-request warmup. Configuration includes prefill graph creation. Preparation includes loading weights.",
            "prepare_seconds": prepared,
            "configuration_seconds": configured,
            "prefill_capture_seconds": prompt_capture,
            "decode_capture_seconds": captured,
            "total_setup_seconds": prepared + configured + captured,
            "prefill_graph_live_bytes": graph_bytes,
            "prefill_savings": prefill_trial(p, queries, prompt_capture),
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

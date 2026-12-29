"""Compare ordinary host readback with queued replay of a known pass schedule.

This is a diagnostic only. The schedule is unknown during normal generation.
The oracle skips the lookup decision on non-copy passes and reads multiple
results at once. It still computes the full draft, verifier and KV commit.
"""

import hashlib
import json
import time
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import all_ids
from benchmarks.forktree.engine import SPAN, lookup, prompt_index
from benchmarks.forktree.native import WIDTH

from .benchmark import POLICIES, parser, prepare_engine, variant
from .comparison.paired import interval, resample

BURST = 16


def burst(copies, first, position):
    # Do not assume the number of accepted tokens when checking allocation
    # bounds. Even if the replay diverges, all pending writes must still fit.
    end = min(len(copies), first + BURST, first + (SPAN - position) // WIDTH)
    if end <= first:
        raise ValueError("No room for a full verification tree")
    for i in range(first + 1, end):
        if copies[i]:
            return i
    return end


def queued(p, prompt, row, limit, output):
    target = all_ids(row)
    copies = row["lookup_rounds"]
    expected = row["block_lengths"]
    ids = [p.prefill(prompt)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    p.search.reset(prompt, ids[0], limit)
    table = prompt_index(prompt)
    i = reads = 0
    while i < len(copies):
        end = burst(copies, i, len(prompt) + len(ids) - 1)
        for step in range(i, end):
            if copies[step]:
                guess = lookup(table, prompt, ids)
                if not guess or step != i:
                    raise ValueError("Copy operation no longer matches the measured path")
                p._copy_plan(ids[-1], guess)
            else:
                p.draft_graph.replay()
            p.target_graph.replay()
            output[step - i].copy_(p.search.result)
        for result in output[: end - i].tolist():
            n = result[0]
            if n != expected[i]:
                raise ValueError("Changed number of accepted tokens")
            ids.extend(result[1 : n + 1])
            i += 1
        reads += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if ids != target:
        raise ValueError("Changed reply or stop")
    return elapsed, reads


def normal(p, prompt, row, limit):
    start = time.perf_counter()
    output, info = p.generate(prompt, limit)
    elapsed = time.perf_counter() - start - info["ttft_ms"] / 1000
    if output != all_ids(row) or any(info[k] != row[k] for k in ("block_lengths", "lookup_rounds")):
        raise ValueError("Unexpected tokens or draft path")
    return elapsed


def summary(groups):
    rows = [r for group in groups for r in group]
    passes = sum(r[0] for r in rows)
    regular, reduced = (sum(r[i] for r in rows) for i in (2, 3))
    a, b = resample([[r[2:] for r in group] for group in groups]).T
    return {
        "requests": len(rows),
        "passes": passes,
        "queued_readbacks": sum(r[1] for r in rows),
        "regular_ms_per_pass": 1000 * regular / passes,
        "queued_ms_per_pass": 1000 * reduced / passes,
        "decode_time_reduction": 1 - reduced / regular,
        "decode_time_reduction_95": interval(1 - b / a),
    }


def memory():
    free, total = torch.cuda.mem_get_info()
    return {
        "active": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak_active": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "device_free": free,
        "device_total": total,
    }


@torch.inference_mode()
def run(args):
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    if trial["policies"][args.policy] != POLICIES[args.policy]:
        raise ValueError("Policy differs from the timing run")
    inputs = cases(args.fork, args.model)
    args.policies = [args.policy]
    result = {
        "policy": args.policy,
        "trial_sha": hashlib.sha256(raw).hexdigest(),
        "max_queued": BURST,
        "memory_bytes": {},
    }
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    base, weights = prepare_engine(args)
    try:
        torch.cuda.synchronize()
        result["prepare_seconds"] = time.perf_counter() - start
        result["memory_bytes"]["packed"] = memory()
        start = time.perf_counter()
        p = variant(base, weights, args.policy, args.pctree)
        torch.cuda.synchronize()
        result["capture_seconds"] = time.perf_counter() - start
        result["memory_bytes"]["captured"] = memory()
        results = torch.empty(
            (BURST, p.search.result.numel()), device="cuda", dtype=p.search.result.dtype
        )
        groups = {}
        for g in MIX:
            group = trial["groups"][g]
            if group["input_sha"] != digest(inputs[g]):
                raise ValueError("Different prompts")
            rows = groups[g] = []
            for i, (case, row) in enumerate(
                zip(inputs[g], group["rows"][args.policy], strict=True)
            ):
                if case["index"] != row["index"]:
                    raise ValueError("Different prompt order")
                a = (p, case["prompt"], row, group["limit"])
                if i % 2:
                    before = normal(*a)
                after, reads = queued(*a, results)
                if not i % 2:
                    before = normal(*a)
                rows.append((len(row["block_lengths"]), reads, before, after))
            result[g] = summary([rows])
            print(g, result[g])
        result["mix"] = summary(list(groups.values()))
        result["memory_bytes"]["replayed"] = memory()
    finally:
        base.close()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--policy", choices=tuple(POLICIES), required=True)
    cli.add_argument("trial", type=Path)
    run(cli.parse_args())

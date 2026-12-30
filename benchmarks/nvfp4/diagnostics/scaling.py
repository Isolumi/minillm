"""How do proposal, verification and attention costs change as the prefix grows?"""

import copy
import gc
import json
from contextlib import contextmanager
from functools import partial
from statistics import fmean
from time import perf_counter_ns

import torch

from benchmarks.forktree.data import digest
from benchmarks.forktree.engine import CONTEXT, REQUEST

from ..benchmark import POLICIES, capture_spine, configure, prepare_engine, spine_parser
from ..comparison import paired, span
from ..comparison.protocol import sequence, validate
from ..comparison.rival import measure
from ..engine import Engine
from ..matrix import Layouts
from ..phases import Timed, analyze, summary
from .grouped import Grouped
from .split import Projection, Scratch

LIMIT = 128
WINDOW = 6
MODES = ("normal", "split_draft", "split_target", "split_both")
GROUPED = ("normal", "split_draft", "grouped_target", "grouped_both")
DRAFT_SPLIT = ("split_draft", "split_both", "grouped_both")


def build(engine, buffers, mode, policy, grouped=None):
    p = copy.copy(engine.depth)
    p.spine = copy.copy(p.spine)
    configure(p, policy)
    if mode in ("split_target", "split_both"):
        for block in p.target_blocks:
            block.out = Projection(block.out, buffers)
    if mode in ("grouped_target", "grouped_both"):
        if grouped is None or not POLICIES[policy].get("prefix_tiles"):
            raise ValueError("Grouped attention requires the paired prefix kernel")
        p.match_rows = False  # The grouped kernel uses consecutive pairs.
        for block in p.target_blocks:
            block.out.lib = grouped
    if mode in DRAFT_SPLIT:
        p.spine.attention = buffers.draft
    capture_spine(p, policy)
    p.generate(REQUEST["ids"], LIMIT)
    return p


def profile(p, prompt, row, mode):
    """Trace six steps from an independently checked prefix with no prompt copies."""
    ids = [p.prefill(prompt)]
    p.search.reset(prompt, ids[0], LIMIT)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for n in row["block_lengths"][:WINDOW]:
            p.draft_graph.replay()
            p.target_graph.replay()
            result = p.search.result.tolist()
            if result[0] != n:
                raise ValueError("Profiler changed the accepted path")
            ids.extend(result[1 : n + 1])
        torch.cuda.synchronize()
    if ids != sequence(row)[: len(ids)]:
        raise ValueError("Profiler changed a decision")
    events = [
        event for event in trace.events() if event.device_type == torch.autograd.DeviceType.CUDA
    ]

    def total(names, layers):
        duration = 0
        for name in names:
            measured = [e.time_range.elapsed_us() for e in events if name in e.name.split("(")[0]]
            if len(measured) != WINDOW * layers:
                raise ValueError(f"Unexpected count for {name}")
            duration += sum(measured)
        return duration / (1000 * WINDOW)

    if mode in DRAFT_SPLIT:
        draft = ("_draft_parts", "_draft_merge")
    else:
        draft = ("draft::attend",) if p.spine.attention is None else ("_decode",)
    target = (
        ("_prefix", "_suffix") if mode in ("split_target", "split_both") else ("verifier::attend",)
    )
    if mode in ("grouped_target", "grouped_both"):
        target = ("verifier::grouped", "verifier::regroup")
    return {"draft_attention": total(draft, 5), "target_attention": total(target, 36)}


def wall_times(batches):
    """Include every request. Resample the same indices for every layout."""
    columns = {
        mode: [
            [r["total_ms"], r["total_ms"] - r["ttft_ms"], len(r["block_lengths"])] for r in batch
        ]
        for mode, batch in batches.items()
    }
    rows = [[v for part in parts for v in part] for parts in zip(*columns.values(), strict=True)]
    draws = paired.resample([rows]).reshape(10000, len(columns), 3)
    baseline = list(columns).index("normal")
    result = {}
    for i, (mode, samples) in enumerate(columns.items()):
        total, decode, passes = map(sum, zip(*samples, strict=True))
        if passes <= 0 or (draws[:, i, 2] <= 0).any() or (draws[:, i, 1] <= 0).any():
            raise ValueError("Expected decode passes for long requests")
        ratio = draws[:, baseline, :2] / draws[:, i, :2]
        result[mode] = {
            "passes": passes,
            "wall_ms_per_pass": decode / passes,
            "wall_ms_per_request": total / len(samples),
            "request_ratio_95": paired.interval(ratio[:, 0]),
            "decode_ratio_95": paired.interval(ratio[:, 1]),
            "identical_to_normal": sum(
                sequence(a) == sequence(b)
                for a, b in zip(batches[mode], batches["normal"], strict=True)
            ),
            "samples": samples,
        }
    return result


@contextmanager
def collections(enabled):
    """Mark full Python heap collections inside the timed generation calls."""
    pauses = []
    start = 0

    def trace(phase, info):
        nonlocal start
        if info["generation"] == 2:
            if phase == "start":
                start = perf_counter_ns()
            elif start:
                pauses.append((perf_counter_ns() - start) / 1e6)

    if enabled:
        gc.callbacks.append(trace)
    try:
        yield pauses
    finally:
        if enabled:
            gc.callbacks.remove(trace)


def group(name, rows, jobs, capacity, *, wall_only=False, trace_gc=False):
    # All four graphs share KV storage. Each generate() starts by rebuilding the prompt.
    modes = tuple(jobs)
    batches = {mode: [] for mode in modes}
    for job in jobs.values():
        job.generate(rows[0]["prompt"], 1)
    stalls = []
    with collections(trace_gc) as pauses:
        for i, row in enumerate(rows):
            start = i % len(modes)
            for mode in modes[start:] + modes[:start]:
                seen = len(pauses)
                batches[mode].extend(measure([row], LIMIT, jobs[mode].generate))
                if len(pauses) > seen:
                    stalls.append(
                        {"index": row["index"], "layout": mode, "gc_ms": sum(pauses[seen:])}
                    )
    target = "grouped" if modes == GROUPED else "split"
    for key, ref in (("split_draft", "normal"), (target + "_both", target + "_target")):
        if any(sequence(a) != sequence(b) for a, b in zip(batches[key], batches[ref], strict=True)):
            raise ValueError("Changing the draft altered a verified reply")
    if modes == GROUPED:
        for key, ref in (("grouped_target", "normal"), ("grouped_both", "split_draft")):
            for a, b in zip(batches[key], batches[ref], strict=True):
                if sequence(a) != sequence(b) or any(
                    a[k] != b[k] for k in ("block_lengths", "lookup_rounds")
                ):
                    raise ValueError("Grouping changed the verified path")
    proof = {"input_sha": digest(rows), "limit": LIMIT}
    if trace_gc:
        proof["collections"] = stalls
    for batch in batches.values():
        validate(proof, name, rows, batch, limit=LIMIT, capacity=capacity)
    if wall_only:
        return {**proof, "requests": len(rows), **wall_times(batches)}
    windows = [
        i
        for i in range(len(rows))
        if all(
            len(rs[i]["block_lengths"]) >= WINDOW and not any(rs[i]["lookup_rounds"][:WINDOW])
            for rs in batches.values()
        )
    ][:2]
    if len(windows) != 2:
        raise ValueError("Missing paired windows")
    result = {**proof, "requests": len(rows), "window_indices": [rows[i]["index"] for i in windows]}
    for mode, p in jobs.items():
        batch = batches[mode]
        steps = [
            step
            for case, r in zip(rows, batch, strict=True)
            for step in analyze(p, case["prompt"], r, LIMIT)
        ]
        traces = [profile(p, rows[i]["prompt"], batch[i], mode) for i in windows]
        result[mode] = {
            **summary(steps),
            "wall_ms_per_pass": sum(r["total_ms"] - r["ttft_ms"] for r in batch) / len(steps),
            "wall_ms_per_request": fmean(r["total_ms"] for r in batch),
            "attention_ms": {k: fmean(t[k] for t in traces) for k in traces[0]},
            "identical_to_normal": sum(
                sequence(a) == sequence(b) for a, b in zip(batch, batches["normal"], strict=True)
            ),
        }
    return result


@torch.inference_mode()
def run(args):
    if args.local or args.out.exists():
        raise ValueError("Use calibrated weights and a new output path")
    args.policies = [args.policy]
    if args.extra_queries and not args.wall_only and args.extra_queries < 2:
        raise ValueError("Use at least two requests for attention profiling")
    capacity = max(CONTEXT, args.longest + LIMIT)
    data = span.dataset(args)
    engine = Engine if args.wall_only else Timed
    base, _ = prepare_engine(args, engine=partial(engine, capacity=capacity))
    try:
        # The four attention modes use the same packed weights. Keep one
        # copy so the 8K prefill has room for its intermediate activations.
        base.depth.layouts = Layouts()
        if args.reference_index:
            base.depth.packed_prompt = False
        buffers = Scratch()
        modes = GROUPED if args.grouped else MODES
        grouped = Grouped(args.work, base.depth.target_blocks[0].out.lib) if args.grouped else None
        jobs = {m: build(base, buffers, m, args.policy, grouped) for m in modes}
        groups = {}
        for name, rows in data.items():
            if not name.endswith("-12"):
                continue
            g = groups[name] = group(
                name, rows, jobs, capacity, wall_only=args.wall_only, trace_gc=args.trace_gc
            )
            print(name, {m: round(g[m]["wall_ms_per_pass"], 3) for m in modes}, flush=True)
    finally:
        base.close()
    result = {
        "scope": "Cold 12-key lookups. FP8 prefill. Rotate the four configurations per request. Passes include CUDA event markers. Attention sums cover two windows at the start of the same queries. The split target excludes its separate output pack from the attention sum. The grouped version includes the merge and pack, and requires the original decisions, copy flags and pass boundaries for each draft.",
        "grouped": args.grouped,
        "packed_prompt": not args.reference_index,
        "window_steps": None if args.wall_only else WINDOW,
        "policy": args.policy,
        "configuration": POLICIES[args.policy],
        "capacity": capacity,
        "groups": groups,
    }
    if args.wall_only:
        result["scope"] = (
            "Cold twelve-key lookups with FP8 prefill. Rotate the layouts within requests. "
            "No graph event markers. Samples contain total ms, decode ms and pass count. "
            "Ratios divide normal time by the listed time. Intervals resample paired prompts "
            "10,000 times and include all timing outliers."
        )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument(
        "--trace-gc",
        action="store_true",
        help="Attribute full Python collections to measured requests",
    )
    cli.add_argument(
        "--reference-index",
        action="store_true",
        help="Build the original table of eight-token windows",
    )
    cli.add_argument(
        "--longest", type=int, choices=tuple(n for n in span.BUDGETS if n <= 8192), default=8192
    )
    cli.add_argument(
        "--extra-queries", type=int, default=0, help="New prompts only at the longest budget"
    )
    cli.add_argument(
        "--wall-only", action="store_true", help="Omit graph event markers and profiler replays"
    )
    cli.add_argument(
        "--grouped",
        action="store_true",
        help="Compare the exact paired-stripe layout with the original kernel",
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

"""How do proposal, verification and attention costs change as the prefix grows?"""

import copy
import json
from functools import partial
from statistics import fmean

import torch

from benchmarks.forktree.data import digest
from benchmarks.forktree.engine import REQUEST

from ..benchmark import POLICIES, configure, parser, prepare_engine
from ..comparison import span
from ..comparison.protocol import sequence, validate
from ..comparison.rival import measure
from ..phases import Timed, analyze, summary
from .split import Projection, Scratch

LIMIT = 128
WINDOW = 6
MODES = ("normal", "split_draft", "split_target", "split_both")


def build(engine, buffers, mode):
    p = copy.copy(engine.depth)
    p.spine = copy.copy(p.spine)
    configure(p, "spine4")
    if mode in ("split_target", "split_both"):
        for block in p.target_blocks:
            block.out = Projection(block.out, buffers)
    if mode in ("split_draft", "split_both"):
        p.spine.attention = buffers.draft
    p.capture(search=p.spine.search, ordered=True, fast_context=True)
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

    draft = (
        ("_draft_parts", "_draft_merge") if mode in ("split_draft", "split_both") else ("_decode",)
    )
    target = (
        ("_prefix", "_suffix") if mode in ("split_target", "split_both") else ("verifier::attend",)
    )
    return {"draft_attention": total(draft, 5), "target_attention": total(target, 36)}


def group(name, rows, jobs, capacity):
    # All four graphs share KV storage. Each generate() starts by rebuilding the prompt.
    batches = {mode: [] for mode in jobs}
    for job in jobs.values():
        job.generate(rows[0]["prompt"], 1)
    for i, row in enumerate(rows):
        start = i % len(MODES)
        for mode in MODES[start:] + MODES[:start]:
            batches[mode].extend(measure([row], LIMIT, jobs[mode].generate))
    for key, ref in (("split_draft", "normal"), ("split_both", "split_target")):
        if any(sequence(a) != sequence(b) for a, b in zip(batches[key], batches[ref], strict=True)):
            raise ValueError("Changing the draft altered a verified reply")
    proof = {"input_sha": digest(rows), "limit": LIMIT}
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
        validate(proof, name, rows, batch, limit=LIMIT, capacity=capacity)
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
    args.policies = ["spine4"]
    length = 8192
    capacity = length + LIMIT
    data = span.inputs(args.model, length)
    base, _ = prepare_engine(args, engine=partial(Timed, capacity=capacity))
    try:
        buffers = Scratch()
        jobs = {m: build(base, buffers, m) for m in MODES}
        groups = {}
        for name, rows in data.items():
            if not name.endswith("-12"):
                continue
            g = groups[name] = group(name, rows, jobs, capacity)
            print(name, {m: round(g[m]["wall_ms_per_pass"], 3) for m in MODES}, flush=True)
    finally:
        base.close()
    result = {
        "scope": "Cold 12-key lookups. FP8 prefill. Rotate the four configurations per request. Passes include CUDA event markers. Attention sums cover two windows at the start of the same queries. The split target uses a separate output pack excluded from the attention sum. Only compare identical replies at a fixed target.",
        "window_steps": WINDOW,
        "configuration": POLICIES["spine4"],
        "capacity": capacity,
        "groups": groups,
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

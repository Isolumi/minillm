"""Attribute GPU time for a cold prompt by length. Profile outside the throughput trial."""

import json
import statistics
import time
from collections import Counter
from functools import partial

import torch

from benchmarks.forktree.engine import REQUEST

from ..benchmark import Engine, prepare_engine, spine_parser, variant
from ..comparison.span import BUDGETS, LIMITS, inputs
from ..profile import kernel_timeline


def group(names, dt):
    """Use QKV, gate and residual kernel boundaries to include complete GEMMs."""
    if len(dt) != len(names) or names.count("_epilogue") != 36 or names.count("_gate_rows") != 36:
        raise ValueError("Expected a full trace with 36 layers")
    if "_restore_pack" in names:
        # One launch ends a projection and prepares the next one. Keep
        # both boundaries in the trace and charge the duration only once.
        events = list(zip(names, dt, strict=True))
        names, dt = [], []
        for name, elapsed in events:
            if name == "_restore_pack":
                names.extend(("_restore", "_normalize_pack"))
                dt.extend((elapsed, 0.0))
            else:
                names.append(name)
                dt.append(elapsed)
    totals = Counter()
    prev = -1
    for idx in (i for i, name in enumerate(names) if name == "_epilogue"):
        norm = names.index("_normalize_pack", prev + 1, idx)
        per = names.index("_per_row", idx)
        out = names.index("_restore", per)
        post = names.index("_normalize_pack", out)
        gate = names.index("_gate_rows", post)
        stop = names.index("_restore", gate)
        if not prev < norm < idx < per < out < post < gate < stop:
            raise ValueError("Unexpected prompt kernel order")
        totals.update(
            qkv=sum(dt[norm + 1 : idx]),
            attention=sum(dt[idx + 1 : per]),
            out=sum(dt[per + 1 : out]),
            gate_up=sum(dt[post + 1 : gate]),
            down=sum(dt[gate + 1 : stop]),
            gate=dt[gate],
            normalization_and_restore=dt[norm] + dt[idx] + dt[per] + dt[out] + dt[post] + dt[stop],
        )
        prev = stop
    totals["first_token_and_features"] = sum(dt[prev + 1 :])
    totals["other"] = sum(dt) - sum(totals.values())
    totals["total"] = sum(dt)
    return totals


def timeline(events):
    """Account for time in start order, then group draft work with the head."""
    layers = {stream for name, stream, _, _ in events if name == "_epilogue"}
    if len(layers) != 1:
        raise ValueError("Expected all prompt layers on one stream")
    main = layers.pop()
    kernels, overlap = kernel_timeline((name, start, end) for name, _, start, end in events)
    # A captured prompt can launch the two draft projections on a second
    # stream during the last two layers. Keep input copies before embedding.
    start = next(i for i, (name, _) in enumerate(kernels) if name == "_epilogue")
    indices = sorted(range(len(events)), key=lambda i: i > start and events[i][1] != main)
    costs = group([kernels[i][0] for i in indices], [kernels[i][1] / 1000 for i in indices])
    costs["overlap"] = overlap / 1000
    costs["kernel_sum"] = costs["total"] + costs["overlap"]
    return costs


def window(p, prompt):
    first = p.prefill(prompt)
    wall = []
    for _ in range(7):
        torch.cuda.synchronize()
        start = time.perf_counter()
        new = p.prefill(prompt)
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - start) * 1e3)
        if first != new:
            raise ValueError("Prefill is not repeatable")
    xs = []
    for _ in range(3):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as trace:
            new = p.prefill(prompt)
            torch.cuda.synchronize()
        if first != new:
            raise ValueError("The profiler changed the first token")
        events = sorted(
            (e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA),
            key=lambda e: e.time_range.start,
        )
        xs.append(
            timeline(
                [
                    (
                        e.name.split("(")[0],
                        e.device_resource_id,
                        e.time_range.start,
                        e.time_range.end,
                    )
                    for e in events
                ]
            )
        )
    item = {k: statistics.mean(row[k] for row in xs) for k in xs[0]}
    print(len(prompt), round(statistics.median(wall), 2), {k: round(v, 2) for k, v in item.items()})
    return {
        "length": len(prompt),
        "wall_median_ms": statistics.median(wall),
        "gpu_mean_ms": item,
        "kernels": len(events),
    }


@torch.inference_mode()
def run(args):
    if args.local or args.out.exists():
        raise ValueError("Use calibrated weights and a new output path")
    args.policies = [args.policy]
    data = inputs(args.model, args.longest)
    capacity = args.longest + max(LIMITS)
    base, w = prepare_engine(args, engine=partial(Engine, capacity=capacity))
    try:
        p = variant(base, w, args.policy, args.pctree)
        prompts = [
            REQUEST["ids"][:128],
            *[v[0]["prompt"] for k, v in data.items() if k.endswith("-1")],
        ]
        result = {
            "scope": "One prompt per length, no prefix reuse. Warm kernels. Report the median of seven synchronized wall times and the mean of three separate GPU profiles.",
            "policy": args.policy,
            "capacity": capacity,
            "windows": [window(p, prompt) for prompt in prompts],
        }
        with args.out.open("x") as dest:
            json.dump(result, dest, indent=2, allow_nan=False)
            dest.write("\n")
    finally:
        base.close()


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument("--longest", type=int, choices=BUDGETS[1:], default=8192)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

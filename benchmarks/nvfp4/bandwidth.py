"""Measure the cost of changing the verifier's weights with fixed CUDA graphs.

Reusing one weight allocation per layout across projections is a cache diagnostic
only. Its outputs are never accepted or fed to a later projection.
"""

import copy
import json
import random
import statistics

import torch
import triton
import triton.language as tl

from benchmarks.forktree.engine import REQUEST
from benchmarks.forktree.native import check, pointers

from .benchmark import POLICIES, parser, prepare_engine, variant


@triton.jit
def _stream(src, dst, N: tl.constexpr):
    i = tl.program_id(0)
    values = tl.load(src + N * i + tl.arange(0, N))
    tl.store(dst + i, tl.sum(values, axis=0))


def times(operations):
    stream = torch.cuda.current_stream()
    graphs = {}
    for name, f in operations.items():
        f()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            f()
        graphs[name] = g
    order = list(graphs)
    rng = random.Random(5090)
    times = {k: [] for k in order}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(order))]
    # Random order. The first iteration of each group is a warmup for that
    # graph, followed by three timed replays of exactly the same operations.
    marker = [torch.cuda.Event(enable_timing=True) for _ in order]
    for iteration in range(41):
        rng.shuffle(order)
        for i, name in enumerate(order):
            graph = graphs[name]
            graph.replay()
            events[i].record()
            for _ in range(3):
                graph.replay()
            marker[i].record()
        marker[-1].synchronize()
        if iteration >= 10:
            for i, name in enumerate(order):
                times[name].append(events[i].elapsed_time(marker[i]) / 3)
    return {
        k: {"median_ms": statistics.median(t), "quartiles_ms": statistics.quantiles(t, n=4)}
        for k, t in times.items()
    }


def projections(layers, name):
    mats = [getattr(b, name) for b in layers]
    destinations = [b.down for b in layers]
    size = sum(t.nbytes for m in mats for t in m.w)
    # Never feed a compressed allocation to a byte-scale kernel.
    alias, by_layout = [], {}
    for m in mats:
        source = by_layout.setdefault((m.scale_bits, m.striped), m)
        view = copy.copy(m)
        view.w = source.w
        view.weight_scale = source.weight_scale
        alias.append(view)

    def replay(sequence):
        for m, down in zip(sequence, destinations, strict=True):
            if name == "gate_up":
                check(
                    m.gate_kernel()(
                        *pointers(*m.x, *m.w, *down.x),
                        1 / down.activation_scale,
                        m.weight_scale * m.activation_scale,
                    )
                )
            else:
                m._project()

    control = "one_address" if len(by_layout) == 1 else "one_per_layout"
    sample = times(
        {
            "distinct": lambda: replay(mats),
            control: lambda: replay(alias),
        }
    )
    original = sample["distinct"]["median_ms"]
    return dict(
        sample,
        payload_bytes=size,
        striped=any(m.striped for m in mats),
        striped_mlp=any(m.striped_mlp for m in mats),
        staged=all(m.staged for m in mats),
        tuned_qkv=any(m.tuned_qkv for m in mats),
        scale_bits_per_layer=[m.scale_bits for m in mats],
        control=control,
        control_resident_bytes=sum(t.nbytes for m in by_layout.values() for t in m.w),
        effective_weight_gb_s=size / 1e6 / original,
        time_drop_fraction=1 - sample[control]["median_ms"] / original,
    )


@torch.inference_mode()
def measure(args):
    if args.out.exists() or args.local:
        raise ValueError("Expected a fresh result path and calibrated target")
    args.policies = [args.policy]
    engine, weights = prepare_engine(args)
    try:
        m = variant(engine, weights, args.policy, args.pctree)
        m.generate(REQUEST["ids"], 32)
        # A high-throughput read plus one checksum per 4096 bytes. Include
        # the scale traffic when calculating effective projection bandwidth.
        x = torch.empty((2**28,), dtype=torch.int, device="cuda").random_()
        out = torch.empty(len(x) // 1024, dtype=torch.int, device="cuda")
        sample = times({"read": lambda: _stream[(out.numel(),)](x, out, 1024, num_warps=4)})["read"]
        report = {
            "gpu": torch.cuda.get_device_name(),
            "policy": args.policy,
            "read": dict(sample, bytes=x.nbytes, gb_s=x.nbytes / 1e6 / sample["median_ms"]),
            "projection": {},
        }
        print("read", report["read"])
        # Gate writes down's input. Measure down before that destructive test.
        for name in ("qkv", "out", "down", "gate_up"):
            skip = int(m.cached_inputs and name == "qkv")
            item = projections(m.target_blocks[skip:], name)
            if skip:
                item["precomputed_bytes"] = sum(t.nbytes for t in m.target_blocks[0].qkv.w)
            report["projection"][name] = item
            print(name, round(item["effective_weight_gb_s"]), round(item["time_drop_fraction"], 3))
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        engine.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument(
        "--policy", choices=[k for k, v in POLICIES.items() if v.get("fused_mlp")], default="fused4"
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        measure(cli.parse_args())

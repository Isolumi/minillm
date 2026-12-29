"""Run with python -m guide.rmsnorm {kernels,runner} --output PATH.

The default compares eager and Triton. For the full suite use
uv run --no-sync --with flashinfer-python==0.7.2.post1 python -m guide.rmsnorm
    MODE --output PATH --backends eager native compiled flashinfer triton
"""
import argparse
import importlib.metadata
import json
import sys
import time
from functools import partial
from pathlib import Path

import torch

from guide.baseline import SAMPLES, WARMUPS, environment, inputs, summary
from guide.request import BASELINE, CAPACITY, EOS, REQUEST, REVISION, TEAM
from minillm.layers import RMSNORM_BACKENDS, get_norm, norm

SHAPES = {
    "decode_hidden": (1, 4096),
    "decode_q": (32, 128),
    "decode_k": (8, 128),
    "prefill_hidden": (1024, 4096),
    "prefill_q": (32768, 128),
    "prefill_k": (8192, 128),
}
REPEATS = 50


def errors(actual, expected):
    delta = (actual.float() - expected.float()).abs()
    relative = delta / expected.float().abs().clamp_min(1e-6)
    return dict(max_abs=delta.max().item(), max_relative=relative.max().item(),
                different=torch.count_nonzero(delta).item())


def time_kernel(fn, x, w):
    # Capture only the microbenchmark, so launch gaps in Python cannot hide
    # sub-microsecond GPU work. The runner benchmark uses ordinary eager dispatch.
    for _ in range(5):
        fn(x, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(REPEATS):
            fn(x, w)
    for _ in range(WARMUPS):
        graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(SAMPLES + 1)]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    events[0].record()
    for event in events[1:]:
        graph.replay()
        event.record()
    events[-1].synchronize()
    return [a.elapsed_time(b) * 1000 / REPEATS for a, b in zip(events, events[1:])]


def resources(fn, x, w):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    output = fn(x, w)
    torch.cuda.synchronize()
    # Only allocations tracked by the PyTorch allocator, excluding live output.
    scratch = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
    del output
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(x, w)
    count = sum(e.device_type == torch.autograd.DeviceType.CUDA
                and not e.name.startswith(("Memcpy", "Memset")) for e in prof.events())
    return dict(kernel_launches=count, torch_scratch_bytes=scratch)


def measure_kernels(backends):
    from minillm.kernels.triton.rmsnorm import configuration, configurations, rmsnorm

    torch.manual_seed(8)
    functions = {name: get_norm(name) for name in backends}
    results = {}
    for label, shape in SHAPES.items():
        m, n = shape
        x = torch.randn(shape, device="cuda", dtype=torch.float16)
        w = torch.randn(n, device="cuda", dtype=x.dtype)
        reference = norm(x, w)
        traffic = 2 * x.nbytes + w.nbytes
        runs, sweep = {}, []
        if "triton" in backends:
            for config in configurations(n):
                fn = partial(rmsnorm, config=config)
                error = errors(fn(x, w), reference)
                sweep.append(dict(config=config, error=error, us=summary(time_kernel(fn, x, w))))
        for name, fn in functions.items():
            actual = fn(x, w)
            error = errors(actual, reference)
            if name == "triton":
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            us = time_kernel(fn, x, w)
            stats = summary(us)
            runs[name] = dict(error=error, us=stats, samples_us=us,
                              effective_GB_s=traffic / (1000 * stats["median"]),
                              **resources(fn, x, w))
            print(label, name, round(stats["median"], 3), "us", error, flush=True)
        results[label] = dict(shape=shape, traffic_bytes=traffic, backends=runs,
                              config=configuration(m, n), sweep=sweep)
    return dict(shapes=results, repeats=REPEATS, seed=8,
                timing="CUDA event microseconds per call, warm graph replay, reused inputs",
                bandwidth="Effective read X and scale plus write Y, includes cache hits",
                relative_floor=1e-6)


def measure_requests(backends):
    from guide.verify import verify
    from minillm.model import load_checkpoint
    from minillm.runner import Runner
    from minillm.tokenizer import encode, tokenizer

    request = json.loads(REQUEST.read_text())
    prompt = request["ids"]
    reference = json.loads((BASELINE / "verified.json").read_text())["ids"]
    tok = tokenizer()
    assert request["revision"] == REVISION and request["stop_ids"] == EOS
    assert request["temperature"] == 0 and not request["enable_thinking"]
    assert len(prompt) == 1024 and encode(tok, request["message"]) == prompt
    assert len(reference) == request["max_tokens"] == 128
    checkpoint = load_checkpoint()
    runners, checks = {}, {}
    for name in backends:
        print("Checking", name, flush=True)
        runner = Runner.from_checkpoint(checkpoint, capacity=CAPACITY, rmsnorm=name)
        assert runner.eos_ids == set(EOS)
        try:
            short = verify(checkpoint, runner, encode(tok, TEAM), 2)
            full = verify(checkpoint, runner, prompt, len(reference))
            if full["ids"] != reference:
                raise AssertionError("Section 07 greedy output differs")
        except AssertionError as exc:
            checks[name] = dict(failed=str(exc))
            print(name, "excluded:", exc, flush=True)
            continue
        checks[name] = dict(short=short, full=full)
        runners[name] = runner

    if "eager" not in runners:
        raise RuntimeError("The reference failed verification")
    records = {key: [] for key in runners}
    # Same resident weights, separate empty prefixes. Alternate the order
    # within each round so neither backend always goes first.
    for i in range(WARMUPS + SAMPLES):
        order = list(runners)
        if i % 2:
            order.reverse()
        for name in order:
            runner = runners[name]
            marks = []
            torch.cuda.synchronize()
            start = time.perf_counter()
            ids = runner.generate(prompt, len(reference), marks)
            total = time.perf_counter() - start
            if ids != reference:
                raise AssertionError(f"{name} output diverged on trial {i}")
            records[name].append(dict(
                warmup=i < WARMUPS, trial=i, order=order.index(name),
                total_ms=total * 1000, ttft_ms=1000 * (marks[0] - start),
                mean_gap_ms=1000 * (marks[-1] - marks[0]) / (len(ids) - 1),
                output_ids=ids,
            ))
        print(i + 1, {k: round(v[-1]["total_ms"], 2) for k, v in records.items()}, flush=True)
    stats = {}
    for name, trials in records.items():
        measured = trials[WARMUPS:]
        stats[name] = {k: summary([t[k] for t in measured])
                       for k in ("total_ms", "ttft_ms", "mean_gap_ms")}
        stats[name]["tokens_per_second"] = 1000 * SAMPLES * len(reference) / sum(
            t["total_ms"] for t in measured)
    print(stats)
    return dict(checks=checks, stats=stats, trials=records, capacity=CAPACITY,
                attention="PyTorch SDPA", cache="contiguous FP16", prefix_reuse=False,
                revision=REVISION, timing="Wall clock, input IDs to output IDs, alternating order, shared weights")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("kernels", "runner"))
    parser.add_argument("--backends", nargs="+", choices=RMSNORM_BACKENDS,
                        default=["eager", "triton"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    if "eager" not in args.backends or len(set(args.backends)) != len(args.backends):
        parser.error("Specify distinct backends including eager")
    report = dict(mode=args.mode, command=sys.argv[1:], environment=environment(),
                  inputs=inputs(), warmups=WARMUPS, samples=SAMPLES,
                  dtype="float16", epsilon=1e-6, backends=args.backends)
    if "flashinfer" in args.backends:
        report["environment"]["packages"]["flashinfer-python"] = importlib.metadata.version(
            "flashinfer-python")
    fn = measure_kernels if args.mode == "kernels" else measure_requests
    report.update(fn(args.backends))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

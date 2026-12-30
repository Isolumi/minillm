"""Measure a warm process after an inter-request pause, with no prefix reuse."""

import argparse
import ctypes as C
import hashlib
import json
import random
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

from . import limits, rival

PAUSES_MS = (0, 250, 5000)
CAPS = (1, 32)
PER_GROUP = 6


@contextmanager
def clocks():
    # Single physical card, same index as monitor.py. Read only.
    nv = C.CDLL("libnvidia-ml.so.1")
    if nv.nvmlInit_v2():
        raise RuntimeError("Could not initialize NVML")
    try:
        card = C.c_void_p()
        if nv.nvmlDeviceGetHandleByIndex_v2(0, C.byref(card)):
            raise RuntimeError("No physical GPU 0")

        def read():
            fields = {}
            for domain, label in ((0, "graphics_mhz"), (2, "memory_mhz")):
                value = C.c_uint()
                if nv.nvmlDeviceGetClockInfo(card, domain, C.byref(value)):
                    raise RuntimeError("Cannot sample clock")
                fields[label] = value.value
            return fields

        yield read
    finally:
        nv.nvmlShutdown()


def subset(inputs):
    """Cover six length quantiles in each workload, independent of output and timing."""
    picked = []
    for name in limits.GROUPS:
        ordered = sorted(inputs[name], key=lambda r: (len(r["prompt"]), r["index"]))
        if len(ordered) < PER_GROUP:
            raise ValueError("Insufficient prompts")
        for i in range(PER_GROUP):
            j = (2 * i + 1) * len(ordered) // (2 * PER_GROUP)
            picked.append((name, ordered[j]))
    return picked


def summarize(samples):
    # Each task contributes a repeated measurement at every delay.
    runs = {}
    for cap in CAPS:
        result = runs[str(cap)] = {}
        base = [r for r in samples if r["cap"] == cap and not r["pause_ms"]]
        for gap in PAUSES_MS:
            rows = [r for r in samples if r["cap"] == cap and r["pause_ms"] == gap]
            differences = []
            for a, b in zip(base, rows, strict=True):
                if (a["group"], a["index"]) != (b["group"], b["index"]):
                    raise ValueError("Unpaired requests")
                differences.append(b["total_ms"] - a["total_ms"])
            result[str(gap)] = {
                "requests": len(rows),
                "median_ms": statistics.median(r["total_ms"] for r in rows),
                "mean_ms": statistics.fmean(r["total_ms"] for r in rows),
                "median_paired_delta_ms": statistics.median(differences),
                "sessions_slower": sum(v > 0 for v in differences),
                "median_graphics_before_mhz": statistics.median(
                    r["before"]["graphics_mhz"] for r in rows
                ),
                "median_memory_before_mhz": statistics.median(
                    r["before"]["memory_mhz"] for r in rows
                ),
            }
    return runs


def experiment(policy, _config, inputs, generate):
    warm = rival.REQUEST["ids"]
    for limit in limits.LIMITS:
        generate(warm, limit)
    rng = random.Random(5090)
    picks = subset(inputs)
    rng.shuffle(picks)
    manifest = [(g, r["index"], r["prompt"]) for g, r in picks]
    data_sha = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
    records = []
    order = [(g, r, cap) for g, r in picks for cap in CAPS]
    rng.shuffle(order)
    with clocks() as read:
        for j, (group, case, limit) in enumerate(order):
            matches = []
            for pause in rng.sample(PAUSES_MS, len(PAUSES_MS)):
                # End every warmup on identical work and an empty request queue.
                generate(warm, 32)
                start = time.perf_counter()
                if pause:
                    time.sleep(pause / 1000)
                before = read()
                wait = 1000 * (time.perf_counter() - start)
                row = rival.measure([case], limit, generate)[0]
                matches.append((row["output_ids"], row["terminal_id"]))
                records.append(
                    {
                        "group": group,
                        "index": case["index"],
                        "cap": limit,
                        "pause_ms": pause,
                        "elapsed_pause_ms": wait,
                        "before": before,
                        "after": read(),
                        "prompt_tokens": len(case["prompt"]),
                        "visible": len(row["output_ids"]),
                        "total_ms": row["total_ms"],
                    }
                )
            if any(x != matches[0] for x in matches):
                raise ValueError("Same cap produced different outputs after a pause")
            print(j + 1, len(order), flush=True)
    return {
        "policy": policy,
        "inputs_sha": data_sha,
        "scope": "Single warm process, three delays in random order on the same prompts. Every prompt begins with fresh logical KV. Requested delays, warmup and clock reads are excluded from request time. Require identical outputs and stop at each cap per engine. GPU 0, read-only NVML observations, no clock locks.",
        "summary": summarize(records),
        "samples": records,
    }


def minute(policy, _config, inputs, generate):
    """Repeat the minute-long pause without any clock queries."""
    prompts = subset(inputs)
    case = min((p for _, p in prompts), key=lambda p: abs(len(p["prompt"]) - 96))
    checkpoints = (0, 0.25, 1.0, 2.0, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0)
    warm = rival.REQUEST["ids"]
    output = []
    matches = set()
    with clocks() as read:
        for tracked in (True, False):
            for _ in range(3):
                generate(warm, 32)
            measurements = []
            for gap in (0, 60):
                log = []
                generate(warm, 32)
                t0 = time.perf_counter()
                if tracked:
                    for t in checkpoints:
                        if t > gap:
                            break
                        if t:
                            time.sleep(max(0, t - (time.perf_counter() - t0)))
                        log.append([round(time.perf_counter() - t0, 3), read()])
                elif gap:
                    time.sleep(gap)
                elapsed = time.perf_counter() - t0
                ticks = []
                for _ in range(6):
                    row = rival.measure([case], 1, generate)[0]
                    matches.add((tuple(row["output_ids"]), row["terminal_id"]))
                    ticks.append([row["total_ms"], read() if tracked else None])
                measurements.append(
                    {"waited": elapsed, "wanted": gap, "clocks": log, "requests": ticks}
                )
                print(
                    tracked,
                    gap,
                    round(elapsed, 3),
                    [round(x[0], 3) for x in ticks],
                    log[-1:] if log else "",
                    flush=True,
                )
            output.append({"polled": tracked, "segments": measurements})
    if len(matches) != 1:
        raise ValueError("The single-token response changed")
    return {
        "policy": policy,
        "prompt_size": len(case["prompt"]),
        "scope": (
            "One prompt, cap 1. Time six requests with empty logical KV after zero "
            "and 60 seconds idle. Repeat without NVML polling. Each pair in requests "
            "contains elapsed milliseconds and the optional clock reading after the call."
        ),
        "series": output,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    other = modes.add_parser("rival")
    rival.arguments(other)
    own = modes.add_parser("run")
    for parser in (own, other):
        parser.add_argument(
            "--minute", action="store_true", help="Check two one-minute pauses on one prompt"
        )
    own.add_argument("--policy", required=True)
    for key in ("work", "pctree", "fork", "out"):
        own.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    measure = minute if args.minute else experiment
    if args.mode == "run":
        from minillm.tokenizer import DEFAULT_MODEL

        args.local = False
        args.model = DEFAULT_MODEL
        result = limits.local(args, measure)
    else:
        result = limits.external(args, measure)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")

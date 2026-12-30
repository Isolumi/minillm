"""Repeat the timed requests with read-only NVIDIA telemetry. Never use this as a speed trial."""

import argparse
import csv
import ctypes as C
import hashlib
import json
import statistics
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from . import rival
from .rival_counts import check_inputs

FIELDS = {
    "temperature.gpu": "gpu_celsius",
    "clocks.gr": "graphics_mhz",
    "clocks.mem": "memory_mhz",
    "power.draw": "draw_watts",
    "power.limit": "limit_watts",
    "utilization.gpu": "gpu_active_percent",
    "utilization.memory": "memory_active_percent",
    "memory.used": "framebuffer_mib",
    "clocks_event_reasons.sw_power_cap": "power_cap",
    "clocks_event_reasons.hw_thermal_slowdown": "hardware_thermal",
    "clocks_event_reasons.sw_thermal_slowdown": "software_thermal",
}
FLAGS = ("power_cap", "hardware_thermal", "software_thermal")
PERIOD = 200
NVML_UNAVAILABLE = (AttributeError, OSError)


def parse(lines):
    rows = []
    for line in csv.reader(lines, skipinitialspace=True):
        if len(line) != len(FIELDS):
            raise ValueError("Partial or unexpected NVIDIA sensor read")
        sample = {}
        for key, item in zip(FIELDS.values(), line, strict=True):
            if key in FLAGS:
                if item not in ("Active", "Not Active"):
                    raise ValueError(f"Unexpected {key} value {item}")
                sample[key] = item == "Active"
            else:
                sample[key] = float(item)
        rows.append(sample)
    if not rows:
        raise ValueError("No sensor data")
    result = {"samples": len(rows), "requested_interval_ms": PERIOD}
    for key in FIELDS.values():
        values = [r[key] for r in rows]
        if key in FLAGS:
            result[key + "_samples"] = sum(values)
        else:
            result[key] = {
                "min": min(values),
                "median": statistics.median(values),
                "mean": statistics.fmean(values),
                "max": max(values),
            }
    return result


@contextmanager
def device_meter():
    """Use the same physical GPU 0 as the sensor sampler. Optional on older drivers."""
    try:
        nv = C.CDLL("libnvidia-ml.so.1")
        energy = nv.nvmlDeviceGetTotalEnergyConsumption
        init = nv.nvmlInit_v2
        device_at = nv.nvmlDeviceGetHandleByIndex_v2
    except NVML_UNAVAILABLE:
        yield lambda: None
        return
    if init():
        yield lambda: None
        return
    try:
        handle = C.c_void_p()
        if device_at(0, C.byref(handle)):
            yield lambda: None
            return

        def read():
            total = C.c_ulonglong()
            if energy(handle, C.byref(total)):
                return None
            return total.value

        yield read
    finally:
        nv.nvmlShutdown()


def consumption(start, end, seconds, rows):
    if start is None or end is None:
        return None
    if end <= start or seconds <= 0:
        raise ValueError("GPU energy counter or time did not advance")
    joules = (end - start) / 1000
    tokens = sum(len(row["output_ids"]) for row in rows)
    return {
        "interval_s": seconds,
        "visible_tokens": tokens,
        "gpu_joules": joules,
        "mean_gpu_w": joules / seconds,
        "gpu_joules_per_visible_token": joules / tokens if tokens else None,
    }


def monitor(generate, data, expected):
    cmd = [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=" + ",".join(FIELDS),
        "--format=csv,noheader,nounits",
        "--loop-ms",
        str(PERIOD),
    ]
    with tempfile.TemporaryFile("w+") as logs, device_meter() as read:
        proc = subprocess.Popen(cmd, stdout=logs)
        try:
            before = read()
            start = time.perf_counter()
            rows = rival.measure(data, 512, generate)
            elapsed = time.perf_counter() - start
            after = read()
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        if proc.returncode not in (0, -15):
            raise RuntimeError(f"nvidia-smi exited {proc.returncode}")
        logs.seek(0)
        report = parse(logs)
    for a, b in zip(rows, expected, strict=True):
        for key in ("index", "output_ids", "terminal_id"):
            if a[key] != b[key]:
                raise ValueError(f"Telemetry replay changed {key}")
    report["matched_requests"] = len(rows)
    report["energy"] = consumption(before, after, elapsed, rows)
    return report


def sample(name, run, data, reference):
    for ids in [rival.REQUEST["ids"], *json.loads((rival.HERE / "warmup.json").read_bytes())]:
        run(ids, 32)
    groups = {}
    for group in ("instructions", "math"):
        groups[group] = monitor(run, data[group], reference[group])
        print(name, group, groups[group])
    return {"policy": name, "groups": groups}


def local(args):
    import torch

    from benchmarks.forktree.data import cases, digest
    from minillm.tokenizer import DEFAULT_MODEL

    from ..benchmark import POLICIES, prepare_engine, variant

    args.local, args.model, args.policies = False, DEFAULT_MODEL, [args.policy]
    trial = json.loads(args.trial.read_bytes())
    if trial["policies"][args.policy] != POLICIES[args.policy]:
        raise ValueError("Unexpected policy")
    data = cases(args.fork, args.model)
    expected = {}
    for group in ("instructions", "math"):
        batch = trial["groups"][group]
        if batch["input_sha"] != digest(data[group]) or batch["limit"] != 512:
            raise ValueError("Prompt IDs or cap changed")
        expected[group] = batch["rows"][args.policy]
    with torch.inference_mode():
        base, weights = prepare_engine(args)
        try:
            p = variant(base, weights, args.policy, args.pctree)
            return sample(args.policy, p.generate, data, expected)
        finally:
            base.close()


def external(args):
    data = json.loads((args.path / "data.json").read_bytes())
    run, info, _ = rival.selected(args)
    expected = {}
    name = rival.name_for(args)
    for path in args.files:
        batch = json.loads(path.read_bytes())
        group = batch["group"]
        if batch["engine"] != name or batch["limit"] != 512 or group in expected:
            raise ValueError("Changed or duplicate external group")
        check_inputs(batch, data[group], info)
        expected[group] = batch["rows"]
    return sample(name, run, data, expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    env = modes.add_parser("rival")
    rival.arguments(env)
    env.add_argument("files", type=Path, nargs=2)
    own = modes.add_parser("run")
    for key in ("fork", "work", "pctree", "out", "trial"):
        own.add_argument("--" + key, type=Path, required=True)
    own.add_argument("--policy", required=True)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = local(args) if args.mode == "run" else external(args)
    files = [args.trial] if args.mode == "run" else args.files
    result["trial_sha"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    with args.out.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")

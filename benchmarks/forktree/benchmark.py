"""Interleave search policies on the same prompts. Keep output IDs for offline checks."""

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch

from minillm.runner import Runner
from minillm.tokenizer import DEFAULT_MODEL

from .data import WORK, cases, digest
from .engine import HERE, REQUEST, Prototype
from .native import CONTEXT, counts
from .prepare import prepare, verify_target

MIX = ("instructions", "math")
SUITES = {
    "mix": MIX,
    "fresh": ("fresh_instructions", "fresh_math", "extra_math"),
    "quality": ("short", "math64", "format"),
    "full": ("short", *MIX, "math64", "format"),
    "dev": ("dev_instructions", "dev_math"),
    "reserve": ("reserve_instructions", "reserve_math"),
}
# The two host controls differ only in the order of the attention reduction.
# In the GPU control the omitted probability mass is retained even with no PMI.
DEVICE = {"device_search": True, "ordered": True, "on": 0.2, "off": 0.45}
ADAPTIVE = {**DEVICE, "local": True, "on": 0.41, "off": 0.35, "discount": 0.30}
POLICIES = {
    "original": {"device_search": False, "ordered": False},
    "ordered": {"device_search": False, "ordered": True},
    "tail": {**DEVICE, "on": 0.0, "off": 0.0},
    "fork": DEVICE,
    "local": {**DEVICE, "local": True},
    "adaptive": ADAPTIVE,
    "hybrid": {**ADAPTIVE, "fast_context": True},
    "reference": None,
}


def metadata():
    source = hashlib.sha256()
    for file in sorted(HERE.iterdir()):
        if file.name == "report.py":
            continue
        if file.suffix in (".py", ".cu", ".cpp", ".sh") or file.name == "scales.json":
            source.update(file.name.encode())
            source.update(file.read_bytes())
    return {
        "model_revision": REQUEST["revision"],
        "source_sha": source.hexdigest(),
        "python": platform.python_version(),
        "packages": {
            key: version(key)
            for key in ("torch", "triton", "transformers", "numpy", "nvidia-cublas", "pyarrow")
        },
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "cuda": torch.version.cuda,
    }


def request(runner, prompt, limit):
    start = time.perf_counter()
    ids, meta = runner(prompt, limit)
    total = 1000 * (time.perf_counter() - start)
    if not ids or len(ids) > limit:
        raise AssertionError("Unexpected output length")
    n = len(ids)
    stop = ids[-1] if ids[-1] in REQUEST["stop_ids"] else None
    visible = ids[:-1] if stop is not None else ids
    assert not set(visible).intersection(REQUEST["stop_ids"])
    assert stop is not None or n == limit
    if meta:
        assert n == 1 + sum(meta["block_lengths"])
        assert len(meta["block_lengths"]) == len(meta["lookup_rounds"])
    return {"output_ids": visible, "terminal_id": stop, "total_ms": total, **meta}


def evaluate(
    runners,
    suite,
    inputs,
    offset,
    dest,
    *,
    policies=POLICIES,
    extra_metadata=None,
    groups=None,
    warmup_limit=128,
):
    # No prefix sharing. All model loading, graph capture and warmup are untimed.
    names = list(runners)
    payload = {
        "environment": {**metadata(), **(extra_metadata or {})},
        "policies": {k: policies[k] for k in names},
        "suite": suite,
        "offset": offset,
        "groups": {},
    }
    for run in runners.values():
        run(REQUEST["ids"], warmup_limit)
    for group in SUITES[suite] if groups is None else groups:
        data = inputs[group]
        limit = 128 if group == "short" else 512
        results = {k: [] for k in names}
        for i, case in enumerate(data):
            # Rotate first position every request and across independent launches.
            start = (i + offset) % len(names)
            for k in names[start:] + names[:start]:
                row = request(runners[k], case["prompt"], limit)
                results[k].append({"index": case["index"], **row})
            if (i + 1) % 32 == 0:
                print(group, i + 1, "of", len(data), flush=True)
        payload["groups"][group] = {"input_sha": digest(data), "limit": limit, "rows": results}
        print(
            group,
            {
                k: round(
                    1000 * sum(len(r["output_ids"]) for r in v) / sum(r["total_ms"] for r in v), 2
                )
                for k, v in results.items()
            },
            flush=True,
        )
        dest.with_suffix(".partial").write_text(json.dumps(payload, allow_nan=False) + "\n")
    dest.with_suffix(".partial").rename(dest)


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(f"Choose a new output path for {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prepare(args.work, offline=True)
    verify_target(args.model)
    inputs = cases(args.work, args.model, remaining=args.suite == "fresh")
    if "reference" in args.policies:
        # Keep the archived FP16 reference in a separate process for VRAM.
        if args.policies != ["reference"]:
            raise ValueError("Use --policies reference separately")
        p = Runner.from_pretrained(args.model, capacity=CONTEXT, rmsnorm="triton")
        return evaluate(
            {"reference": lambda x, n: (p.generate(x, n), {})},
            args.suite,
            inputs,
            args.offset,
            args.out,
        )
    if len(args.policies) != len(set(args.policies)):
        raise ValueError("Duplicate policy")
    base = Prototype(args.work, args.model)
    try:
        runners = {}
        tables = None
        for name in args.policies:
            # Each capture holds its own graphs. Only one request uses the shared
            # weights, scratch buffers and logical KV prefix at a time.
            p = copy.copy(base)
            options = POLICIES[name].copy()
            if options.pop("device_search"):
                if tables is None:
                    tables = counts(base.products.lib, args.work, args.model)
                options["tables"] = tables
            p.capture(**options)
            runners[name] = p.generate
        evaluate(runners, args.suite, inputs, args.offset, args.out)
    finally:
        base.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--policies", nargs="+", choices=tuple(POLICIES), default=["original", "ordered", "fork"]
    )
    parser.add_argument("--suite", choices=tuple(SUITES), default="mix")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())

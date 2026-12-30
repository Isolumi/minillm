"""Compare the pinned tqLLM DSpine controller through its native ID interface."""

import argparse
import hashlib
import math
import os
import subprocess
from pathlib import Path

from benchmarks.nvfp4.comparison import rival

REVISION = "d1c788e835035d225416db1428d3b0850ed6d270"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(line):
    fields = line.split()
    if len(fields) < 8 or fields[0] != "TOKENS":
        raise RuntimeError(f"tqLLM did not return a complete reply ({line[:75]!r})")
    duration, first = map(float, fields[1:3])
    cached, rounds, drafts, accepted = map(int, fields[3:7])
    ids = list(map(int, fields[7:]))
    if not (math.isfinite(duration) and 0 < first <= duration):
        raise ValueError("Invalid tqLLM timing")
    if min(cached, rounds, accepted) < 0 or drafts < accepted:
        raise ValueError("Invalid tqLLM counters")
    if any(not 0 <= i < 151936 for i in ids):
        raise ValueError("Invalid tqLLM token")
    return ids, {
        "native_ms": duration,
        "ttft_ms": first,
        "cached_tokens": cached,
        "rounds": rounds,
        "drafted": drafts,
        "accepted_drafts": accepted,
    }


def run(args):
    if any(k.startswith("TQLLM_") for k in os.environ):
        raise ValueError("Remove tqLLM tuning overrides before running a control")
    root = args.work.resolve()
    if (root / "sha").read_text().strip() != REVISION:
        raise ValueError("Wrong tqLLM build")
    binary = root / "runner"
    target = args.models / f"Qwen3-8B-{args.precision}.gguf"
    draft = root / "spine.gguf"
    flags = [args.width, int(args.exact), args.window]
    name = f"tqllm_{args.precision}_w{flags[0]}_e{flags[1]}_d{flags[2]}"
    settings = {
        "checkpoint_revision": rival.REQUEST["revision"],
        "input_tokenizer_revision": rival.REQUEST["revision"],
        "target": target.name,
        "target_sha256": digest(target),
        "draft": "tencent/Qwen3-8B-DSpine-b16",
        "draft_revision": rival.SPINE_REV,
        "draft_sha256": digest(draft),
        "width": args.width,
        "verification": "chain",
        "exact": args.exact,
        "draft_window": args.window,
        "kv": "bf16",
        "prefix_reuse": False,
        "context_length": 1152,
        "scratch_rows": 17,
    }
    env = {"packages": {"tqllm": REVISION}, "runner_sha256": digest(binary)}
    print(name, flush=True)
    with subprocess.Popen(
        [binary, target, draft, *map(str, flags)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        if process.stdout.readline().strip() != "READY":
            raise RuntimeError("tqLLM did not initialize")

        def generate(prompt, limit):
            print(len(prompt), limit, *prompt, file=process.stdin, flush=True)
            return decode(process.stdout.readline())

        rival.record(
            args,
            name,
            generate,
            settings,
            env,
            inputs_file=args.inputs_file,
            native_timer=True,
        )
        process.stdin.close()
        if process.wait():
            raise RuntimeError("tqLLM failed while unloading")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inputs-file", type=Path)
    p.add_argument("--groups", nargs="+", default=["pilot_instructions", "pilot_math"])
    p.add_argument(
        "--precision", choices=["Q4_K_M", "Q4_K_S", "Q3_K_S"], default="Q4_K_M"
    )
    p.add_argument("--width", type=int, choices=range(1, 16), default=7)
    p.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--window", type=int, choices=(-1, 0, 64, 128, 256, 512), default=-1)
    run(p.parse_args())

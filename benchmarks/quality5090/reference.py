"""Prepare the frozen WikiText split and FP16 last hidden states once per evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from benchmarks.forktree.prepare import verify_target
from benchmarks.nvfp4 import language
from minillm.tokenizer import DEFAULT_MODEL

from .common import (
    IDS_SHA,
    LENGTH,
    LOCK_SHA,
    START,
    WINDOWS,
    array_sha,
    load_ids,
    lock,
    sha,
)


def prepare(directory, parquet, model):
    study = lock()
    directory.mkdir(parents=True, exist_ok=True)
    windows, tail = language.read(parquet, model)
    if tail != 70 or array_sha(windows.numpy()) != IDS_SHA:
        raise ValueError("Unexpected WikiText token stream")
    if study["protocol"]["distribution"]["sha256"] != language.SHA:
        raise ValueError("Different WikiText file")
    if (directory / "ids.npy").exists():
        if not np.array_equal(load_ids(directory), windows.numpy()):
            raise ValueError("Changed inputs")
    else:
        np.save(directory / "ids.npy", windows.numpy())
    load_ids(directory)
    return windows


@torch.inference_mode()
def save(directory, model, windows, original):
    verify_target(model)
    previous = json.loads(original.read_bytes())
    if not (
        previous["ids_sha256"] == IDS_SHA
        and previous["window_length"] == LENGTH
        and previous["excluded_prefix"] == START
        and previous["complete_windows"] == WINDOWS
        and previous["parquet_sha256"] == language.SHA
        and previous["revision"] == lock()["fingerprints"]["model_revision"]
    ):
        raise ValueError("Original language audit does not match")
    if (directory / "teacher.json").exists():
        raise FileExistsError(directory / "teacher.json")
    states = language.reference(model, windows).numpy()
    index = json.loads((model / "model.safetensors.index.json").read_bytes())
    key = "lm_head.weight"
    with safe_open(model / index["weight_map"][key], framework="pt", device="cpu") as f:
        head = f.get_tensor(key).half().numpy()
    np.save(directory / "states.npy", states)
    np.save(directory / "head.npy", head)
    reference = previous["policies"][lock()["candidate"]]
    meta = {
        "ids": IDS_SHA,
        "lock": LOCK_SHA,
        "original": sha(original),
        "states": array_sha(states),
        "head": array_sha(head),
        "fp16_correct": reference["fp16_correct"],
        "fp16_perplexity": reference["fp16_perplexity"],
    }
    with (directory / "teacher.json").open("x") as f:
        json.dump(meta, f, allow_nan=False, indent=2)
        f.write("\n")
    print(meta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--parquet", required=True, type=Path)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli.add_argument(
        "--audit", type=Path, help="Frozen language.json. Omit for a CPU input check."
    )
    args = cli.parse_args()
    windows = prepare(args.directory, args.parquet, args.model)
    print(windows.shape, IDS_SHA, flush=True)
    if args.audit:
        save(args.directory, args.model, windows, args.audit)

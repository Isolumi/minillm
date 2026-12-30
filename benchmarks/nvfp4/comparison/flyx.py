"""Run a pinned flyx NVFP4 control with its native speculation controller."""

import argparse
import ctypes as C
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

from benchmarks.nvfp4.comparison import rival

REVISION = "204261645738d01f808b078bf3c0345ca6b66df8"
DRAFTS = {
    "spine": ("dspine", rival.SPINE_REV),
    "spark": ("dspark", rival.DSREV),
    **{k: ("dflash2_" + k, v["revision"]) for k, v in rival.DFLASH2.items()},
}
TYPES = {"auto": -1, "chain": 0, "tree": 1}
P = C.POINTER(C.c_int32)


def load_probe(path):
    lib = C.CDLL(str(path))
    lib.probe_load.argtypes = [C.c_char_p] * 3 + [C.c_int] * 4 + [C.c_char_p] * 2
    lib.probe_request.argtypes = [P, C.c_int, C.c_int, P, P]
    lib.probe_close.argtypes = []
    lib.probe_close.restype = None
    lib.probe_error.argtypes = []
    lib.probe_error.restype = C.c_char_p
    return lib


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def target_tensors(names):
    """Ignore only the static FP8 KV scales. flyx uses KV16 or dynamic scales."""
    scales = {
        f"model.layers.{i}.self_attn.{axis}_proj.{axis}_scale" for i in range(36) for axis in "kv"
    }
    if {k for k in names if k.endswith((".k_scale", ".v_scale"))} != scales:
        raise ValueError("Expected 36 K and 36 V calibration scales")
    return [k for k in names if k not in scales]


def export(source, dest):
    from flyx_convert.convert import SafeTensors, convert

    if dest.exists():
        raise FileExistsError(dest)
    original = SafeTensors.names
    with patch.object(SafeTensors, "names", lambda self: target_tensors(original(self))):
        convert(str(source), str(dest), draft_dir=None, repo="nvidia/Qwen3-8B-NVFP4")


def run(args):
    if any(k.startswith("FLYX_") for k in os.environ):
        raise ValueError("Remove flyx tuning overrides before running a control")
    root = args.work.resolve()
    lib = load_probe(root / "probe.so")
    directory, sha = DRAFTS[args.draft]
    config = {
        "checkpoint_revision": rival.NVREV,
        "source": "nvidia/Qwen3-8B-NVFP4",
        "draft": directory,
        "draft_revision": sha,
        "draft_weights": args.precision,
        "kv": args.kv,
        "draft_shape": args.shape,
        "aggressive": args.aggressive,
        "context_length": 1152,
        "width": args.width,
        "input_tokenizer_revision": rival.REQUEST["revision"],
        "prefix_reuse": False,
        "relaxed_acceptance": False,
    }
    name = f"flyx_{args.draft}_{args.precision}_{args.shape}_w{args.width}_kv{args.kv}"
    if args.aggressive:
        name += "_aggressive"
    description = C.create_string_buffer(512)
    info = {
        "packages": {"flyx": REVISION},
        "binaries": {k: digest(root / k) for k in ("probe.so", "build/bin/libflyx-cuda.so")},
    }
    config["target_sha256"] = digest(root / "qwen.flyx")
    config["drafter_sha256"] = digest(args.path / directory / "model.safetensors")
    params = f"draft_weights={args.precision}" if args.precision != "auto" else ""
    rc = lib.probe_load(
        os.fsencode(root / "qwen.flyx"),
        os.fsencode(root / "build/bin"),
        os.fsencode(args.path.resolve() / directory),
        args.width,
        args.kv,
        TYPES[args.shape],
        args.aggressive,
        params.encode(),
        description,
    )
    if rc:
        raise RuntimeError(lib.probe_error().decode())
    try:
        config["active"] = description.value.decode().strip()
        if args.precision != "auto" and args.precision not in config["active"].split():
            raise ValueError(f"Wrong active draft precision in {config['active']}")
        print(name, config["active"], flush=True)

        def generate(prompt, limit):
            output = (C.c_int32 * limit)()
            counters = (C.c_int32 * 3)()
            n = lib.probe_request(
                (C.c_int32 * len(prompt))(*prompt), len(prompt), limit, output, counters
            )
            if n < 0:
                raise RuntimeError(lib.probe_error().decode())
            return output[:n], {
                "cached_tokens": 0,
                "rounds": counters[0],
                "accepted_drafts": counters[1],
                "drafted": counters[2],
            }

        rival.record(args, name, generate, config, info, inputs_file=args.inputs_file)
    finally:
        lib.probe_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", nargs="+", default=["pilot_instructions", "pilot_math"])
    p.add_argument("--inputs-file", type=Path)
    p.add_argument("--draft", choices=tuple(DRAFTS), default="spine")
    p.add_argument("--precision", choices=("auto", "nvfp4", "q8", "exact"), default="auto")
    p.add_argument("--shape", choices=tuple(TYPES), default="auto")
    p.add_argument("--width", type=int, choices=range(33), default=0)
    p.add_argument("--kv", type=int, choices=[0, 8, 16], default=16)
    p.add_argument("--aggressive", action="store_true")
    run(p.parse_args())

"""Export additional vLLM controls with FP8 and NVFP4 vocabulary projections.

The NVIDIA checkpoint excludes lm_head from quantization. Use the same
development activations as MiniLLM to make two more ModelOpt-format inputs
for the unmodified runtime. No candidate shortlist or custom vLLM code.
"""

import ctypes as C
import hashlib
import json
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from benchmarks.forktree.data import cases
from benchmarks.forktree.prepare import verify_target

from ..benchmark import parser
from ..calibration import OUTPUT_SHA, calibrate, fit, samples
from .stage import write

HEAD = "lm_head.weight"
INDEX = "model.safetensors.index.json"


def fp8(hidden, weight):
    scale = weight.abs().amax().float() / 448
    return {
        HEAD: (weight.float() / scale).clamp_(-448, 448).to(torch.float8_e4m3fn),
        "lm_head.weight_scale": scale,
        "lm_head.input_scale": hidden.abs().amax().float() / 448,
    }


def nv4(hidden, weight, work):
    lib = C.CDLL(str((work / "feedback.so").resolve()))
    lib.feedback.argtypes = [C.c_void_p] * 6 + [C.c_int] * 5 + [C.c_float]
    bits, factors, scale = fit(lib, hidden, weight)
    r, c = bits.shape[:2]
    # Convert our MMA tile layout to row-major pairs of FP4 values and
    # row-major E4M3 scales, one scale for each group of 16 weights.
    values = bits.view(r, c, 8, 4, 2, 2, 4).permute(0, 5, 2, 1, 4, 3, 6).reshape(r * 16, c * 32)
    scales = factors.view(r, c, 8, 2, 4).permute(0, 3, 2, 1, 4).reshape(r * 16, c * 4)
    return {
        HEAD: values,
        "lm_head.weight_scale": scales.view(torch.float8_e4m3fn),
        "lm_head.weight_scale_2": scale.float(),
        "lm_head.input_scale": hidden.abs().amax().float() / (448 * 6),
    }


def update_config(source, index, name):
    config = json.loads((source / "config.json").read_bytes())
    legacy = json.loads((source / "hf_quant_config.json").read_bytes())
    cfg = config["quantization_config"]
    spec = legacy["quantization"]
    if cfg["ignore"] != ["lm_head"] or spec["exclude_modules"] != ["lm_head"]:
        raise ValueError("Expected the default NVIDIA output head")
    cfg["ignore"] = []
    spec["exclude_modules"] = []
    if name == "fp8":
        layers = {
            k.removesuffix(".weight_scale_2"): {"quant_algo": "NVFP4", "group_size": 16}
            for k in index["weight_map"]
            if k.endswith(".weight_scale_2")
        }
        if len(layers) != 36 * 7:
            raise ValueError("Missing NVFP4 body weights")
        layers["lm_head"] = {"quant_algo": "FP8"}
        for item in (cfg, spec):
            item.update(quant_algo="MIXED_PRECISION", quantized_layers=layers, group_size=16)
    elif name != "nv4":
        raise ValueError("Unknown output precision")
    return config, legacy


def size(weights):
    return sum(t.numel() * t.element_size() for t in weights.values())


def share(path, original):
    """Omit the redundant draft head to use vLLM's normal sharing path."""
    source = path / "flat_dspark"
    draft = load_file(source / "model.safetensors")
    head = draft.pop(HEAD)
    if head.dtype != original.dtype or not torch.equal(head, original):
        raise ValueError("Cannot share a different draft head")
    destination = path / "shared_dspark"
    destination.mkdir()
    (destination / "config.json").symlink_to((source / "config.json").resolve())
    save_file(draft, destination / "model.safetensors", metadata={"format": "pt"})


def convert(hidden, weight, work, *, path, modes, share_draft=False):
    source = path / "nv_kv16"
    index = json.loads((source / INDEX).read_bytes())
    last = index["weight_map"][HEAD]
    shard = load_file(source / last)
    if not torch.equal(shard[HEAD].to(device=weight.device, dtype=weight.dtype), weight):
        raise ValueError("The NVIDIA and original Qwen output weights do not match")
    if share_draft:
        share(path, shard[HEAD])
    before = size(shard)
    del shard[HEAD]
    for name in modes:
        destination = path / ("nv_kv16_head_" + name)
        destination.mkdir()
        manifest = json.loads((source / INDEX).read_bytes())
        config, legacy = update_config(source, manifest, name)
        data = fp8(hidden, weight) if name == "fp8" else nv4(hidden, weight, work)
        replaced = {**shard, **{k: v.cpu().contiguous() for k, v in data.items()}}
        for key in data:
            manifest["weight_map"][key] = last
        # A count including packed pairs is not a model parameter count.
        manifest["metadata"].pop("total_parameters", None)
        manifest["metadata"]["total_size"] += size(replaced) - before
        save_file(replaced, destination / last, metadata={"format": "pt"})
        write(destination / INDEX, manifest)
        write(destination / "config.json", config)
        write(destination / "hf_quant_config.json", legacy)
        for item in source.iterdir():
            if item.is_file() and not (destination / item.name).exists():
                (destination / item.name).symlink_to(item.resolve())
        info = {
            "format": name,
            "calibration": OUTPUT_SHA,
            "positions": len(hidden),
            "head_bytes": size(data),
            "shard_sha256": hashlib.sha256((destination / last).read_bytes()).hexdigest(),
        }
        write(destination / "head.json", info)
        print(info, flush=True)


if __name__ == "__main__":
    cli = parser(__doc__, output=False)
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--share-draft", action="store_true")
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument("--modes", nargs="+", choices=("fp8", "nv4"), default=["fp8", "nv4"])
    args = cli.parse_args()
    verify_target(args.model)
    inputs = cases(args.fork, args.model)
    calibrate(
        args.model,
        args.work,
        samples(inputs, json.loads(args.dev.read_bytes())),
        head_only=True,
        projection=partial(convert, path=args.path, modes=args.modes, share_draft=args.share_draft),
    )

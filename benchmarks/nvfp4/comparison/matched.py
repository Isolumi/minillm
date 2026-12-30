"""Put MiniLLM's calibrated target matrices in a vLLM-readable NVFP4 checkpoint.

Keep the NVIDIA norms, embedding, vocabulary head, per-tensor activation
scales and config. Only the four linear weight groups in each Qwen block
change. Split groups like Q/K/V retain their common tensor scale.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from benchmarks.forktree.engine import REQUEST
from benchmarks.forktree.prepare import verify

from ..calibration import OUTPUT_SHA
from ..diagnostics.layout import row_major
from .quantize_head import INDEX
from .stage import WEIGHTS, write

GROUPS = {
    "qkv": (("self_attn.q", 4096), ("self_attn.k", 1024), ("self_attn.v", 1024)),
    "out": (("self_attn.o", 4096),),
    "gate_up": (("mlp.gate", 12288), ("mlp.up", 12288)),
    "down": (("mlp.down", 4096),),
}


def layer(tensors, index):
    for name, sections in GROUPS.items():
        bits, scales = row_major(tensors[name + ".bits"], tensors[name + ".scales"])
        alpha = tensors[name + ".global"].float()
        if alpha.shape or not 0 < alpha.item() < float("inf"):
            raise ValueError("Invalid projection scale")
        sizes = [n for _, n in sections]
        for (proj, _), w, s in zip(sections, bits.split(sizes), scales.split(sizes), strict=True):
            key = f"model.layers.{index}.{proj}_proj."
            yield key + "weight", w
            yield key + "weight_scale", s
            yield key + "weight_scale_2", alpha.clone()


def replace(weights, name, tensor):
    if name not in weights:
        raise ValueError(f"Missing tensor {name}")
    old = weights[name]
    if old.dtype != tensor.dtype or old.shape != tensor.shape:
        raise ValueError(f"Unexpected type or shape for {name}")
    weights[name] = tensor


def fingerprint(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(path, work, head):
    base = "nv_kv16" if head == "bf16" else f"nv_kv16_head_{head}"
    source = path / base
    dest = path / (base + "_matched")
    cal = work / "calibration"
    manifest = json.loads((cal / "manifest.json").read_bytes())
    if (
        manifest["samples"] != OUTPUT_SHA
        or manifest["revision"] != REQUEST["revision"]
        or len(manifest["layers"]) != 36
    ):
        raise ValueError("Expected the frozen Qwen calibration")
    index = json.loads((source / INDEX).read_bytes())["weight_map"]
    for file, expected in WEIGHTS.items():
        verify(path / "nv_kv16" / file, expected)
    for i, digest in enumerate(manifest["layers"]):
        verify(cal / f"{i}.safetensors", digest)
    dest.mkdir()
    count = 0
    shards = {}
    # Load one source shard at a time. A layer can straddle a shard boundary.
    for filename in sorted(set(index.values())):
        if not filename.endswith(".safetensors") or Path(filename).name != filename:
            raise ValueError("Unexpected filename in checkpoint index")
        weights = load_file(source / filename)
        if set(weights) != {k for k, v in index.items() if v == filename}:
            raise ValueError("Checkpoint index does not match shard")
        for i in range(36):
            if not any(k.startswith(f"model.layers.{i}.") for k in weights):
                continue
            packed = load_file(cal / f"{i}.safetensors")
            for k, v in layer(packed, i):
                if index[k] == filename:
                    replace(weights, k, v)
                    count += 1
        new = dest / filename
        save_file(weights, new, metadata={"format": "pt"})
        reread = load_file(new)
        for k, v in weights.items():
            if not torch.equal(
                v.reshape(-1).view(torch.uint8), reread[k].reshape(-1).view(torch.uint8)
            ):
                raise ValueError(f"Tensor changed after saving {k}")
        del weights, reread
        shards[filename] = fingerprint(new)
    if count != 36 * 7 * 3:
        raise ValueError("Incomplete export")
    for item in source.iterdir():
        if item.name == "head.json":
            head_info = json.loads(item.read_bytes())
            head_info["source_shard_sha256"] = head_info["shard_sha256"]
            head_info["shard_sha256"] = shards[index["lm_head.weight"]]
            write(dest / item.name, head_info)
            continue
        if item.is_file() and item.name not in shards and not item.name.endswith(".safetensors"):
            (dest / item.name).symlink_to(item.resolve())
    metadata = {
        "linear_projections": count // 3,
        "calibration_sha": fingerprint(cal / "manifest.json"),
        "weight_shards": shards,
        "unchanged": ["norms", "embedding", "lm_head", "input_scale"],
    }
    write(dest / "matched.json", metadata)
    print(dest, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--lm-head", choices=("bf16", "fp8", "nv4"), default="bf16")
    args = parser.parse_args()
    export(args.path, args.work, args.lm_head)

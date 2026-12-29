"""Stage IDs without labels, the original DSpark tensors and a BF16 KV option for vLLM."""

import argparse
import json
import shutil
from pathlib import Path

from benchmarks.forktree.data import WORK, cases
from benchmarks.forktree.prepare import verify
from benchmarks.pctree.prepare import WORK as PCTREE
from benchmarks.pctree.prepare import prepare
from minillm.tokenizer import DEFAULT_MODEL

WEIGHTS = {
    "model-00001-of-00002.safetensors": "6c13ef7322f4e5460858782e32da7e34b6c6fa8148cbeb70abcd2b44455d43f0",
    "model-00002-of-00002.safetensors": "cf084e6b0e9f4bed9d15b6a454c34c0a1e8c4b74668db62b4063defc5a601c96",
}


def write(path, contents):
    path.write_text(json.dumps(contents, indent=2) + "\n")


def draft(source, dest):
    """The two libraries use different names for the confidence projection."""
    dest.mkdir()
    config = json.loads((source / "config.json").read_bytes())
    for name, value in config["dspark_config"].items():
        if name in config and config[name] != value:
            raise ValueError(f"Conflicting DSpark field {name}")
        config[name] = value
    write(dest / "config.json", config)
    filename = "model.safetensors"
    with (source / filename).open("rb") as old, (dest / filename).open("xb") as new:
        header = old.read(8)
        size = int.from_bytes(header, "little")
        tensors = json.loads(old.read(size))
        for key in ("weight", "bias"):
            tensors[f"confidence_head.proj.{key}"] = tensors.pop(f"confidence_head.linear.{key}")
        blob = json.dumps(tensors, separators=(",", ":")).encode()
        if len(blob) > size:
            raise ValueError("Header no longer fits")
        new.write(header + blob.ljust(size, b" "))
        shutil.copyfileobj(old, new, 8 << 20)


def target(source, dest):
    """Keep the exact NVIDIA shards. Remove only the FP8 KV override from the two configs."""
    for filename, sha in WEIGHTS.items():
        verify(source / filename, sha)
    dest.mkdir()
    for path in source.iterdir():
        if not path.is_file():
            continue
        out = dest / path.name
        if path.name in ("config.json", "hf_quant_config.json"):
            config = json.loads(path.read_bytes())
            if path.name == "config.json":
                if config["quantization_config"].pop("kv_cache_scheme")["num_bits"] != 8:
                    raise ValueError("Expected 8-bit KV metadata")
            elif config["quantization"].pop("kv_cache_quant_algo") != "FP8":
                raise ValueError("Expected FP8 KV metadata")
            write(out, config)
        else:
            out.symlink_to(path.resolve())


def export(inputs):
    sources = {
        k: [{"index": x["index"], "prompt": x["prompt"]} for x in batch]
        for k, batch in inputs.items()
    }
    for task, count in [("instructions", 12), ("math", 18)]:
        sources["pilot_" + task] = sources["dev_" + task][:count]
    return sources


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fork", type=Path, default=WORK)
    cli.add_argument("--pctree", type=Path, default=PCTREE)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli.add_argument(
        "--nv", type=Path, required=True, help="Pinned nvidia/Qwen3-8B-NVFP4 directory"
    )
    cli.add_argument("--out", type=Path, required=True, help="New directory for vLLM inputs")
    args = cli.parse_args()
    inputs = export(cases(args.fork, args.model, remaining=True))
    args.out.mkdir(parents=True)
    write(args.out / "data.json", inputs)
    draft(prepare(args.pctree, offline=True), args.out / "flat_dspark")
    target(args.nv, args.out / "nv_kv16")

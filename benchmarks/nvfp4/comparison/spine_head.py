"""Attach a BF16 vocabulary matrix to DSpine independently of vLLM's target LM head."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from benchmarks.forktree.prepare import verify
from benchmarks.nvfp4.comparison.stage import WEIGHTS, write

CONFIG = "77b77b060cdacd740e1b719c1154cf3dc5a719d070a0fd13c58469c623254286"
BODY = "76414e36946fc8bf4b7875c1b0152b3a360830c9c4286872348cdd912623fd0f"


def configure(source, block):
    cfg = json.loads((source / "config.json").read_bytes())
    refine = cfg["dflash_config"]["selected_prefix_last_write_refine"]
    if block not in (16, 24, 32) or refine["head_topk"] != 16:
        raise ValueError("Unexpected block or transition count")
    cfg.update(
        has_own_lm_head=True,
        block_size=block,
        code_bridge_second_pass={
            "mode": "serial_table",
            "first_exact": cfg["num_hidden_layers"] - 1,
            "head_topk": refine["head_topk"],
        },
    )
    return cfg


def stage(path):
    source = path / "dspine"
    body = source / "model.safetensors"
    verify(source / "config.json", CONFIG)
    verify(body, BODY)
    shard = path / "nv_kv16" / "model-00002-of-00002.safetensors"
    verify(shard, WEIGHTS[shard.name])
    head = path / "dspine_head.safetensors"
    if head.exists():
        raise FileExistsError(head)
    with safe_open(shard, framework="pt", device="cpu") as f:
        weight = f.get_tensor("lm_head.weight")
        if (
            tuple(weight.shape) != (151936, 4096)
            or f.get_slice("lm_head.weight").get_dtype() != "BF16"
        ):
            raise ValueError("Unexpected Qwen3-8B vocabulary projection")
        save_file({"lm_head.weight": weight}, head)
    with safe_open(body, framework="pt", device="cpu") as f:
        mapping = dict.fromkeys(f.keys(), "model-00001-of-00002.safetensors")
    if "lm_head.weight" in mapping:
        raise ValueError("A draft without its own head is required")
    mapping["lm_head.weight"] = "model-00002-of-00002.safetensors"
    for block in (16, 24, 32):
        dest = path / f"dspine_head_{block}"
        dest.mkdir()
        (dest / "model-00001-of-00002.safetensors").symlink_to(body.resolve())
        (dest / "model-00002-of-00002.safetensors").symlink_to(head.resolve())
        write(dest / "model.safetensors.index.json", {"weight_map": mapping})
        write(dest / "config.json", configure(source, block))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, required=True)
    stage(cli.parse_args().path)

"""Prepare NVFP4 speculative models inside the TensorRT Edge-LLM environment."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def quantize(path, model, kind="dspark"):
    from tensorrt_edgellm.quantization.models.dflash_draft import (
        quantize_and_export_dflash_draft,
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = json.loads((path / "data.json").read_bytes())

    def development():
        for group, n in (("dev_instructions", 24), ("dev_math", 36)):
            for item in prompts[group][:n]:
                yield tokenizer.decode(item["prompt"])

    destination = "draft_nvfp4" if kind == "dspark" else f"draft_{kind}"
    quantize_and_export_dflash_draft(
        str(model),
        str(path / f"flat_{kind}"),
        str(path / destination),
        quantization="nvfp4",
        lm_head_quantization="nvfp4",
        dtype="fp16",
        text_dataset=development,
        num_samples=60,
    )


def body(path):
    # vLLM 0.36.0 Qwen3DSparkForCausalLM builds its output head without a
    # quantizer. Use the original BF16 embedding and head for that runtime.
    src = path / "draft_nvfp4"
    dest = path / "spark4body"
    dest.mkdir()
    config = json.loads((src / "config.json").read_bytes())
    meta = json.loads((src / "hf_quant_config.json").read_bytes())
    spec = json.loads((path / "nv_kv16/config.json").read_bytes())["quantization_config"]
    if not (
        meta["quantization"]["quant_algo"] == spec["quant_algo"] == "NVFP4"
        and meta["quantization"]["group_size"] == 16
        and meta["quantization"]["exclude_modules"] == ["fc"]
    ):
        raise ValueError("Unexpected draft quantization configuration")
    spec["producer"] = meta["producer"]
    spec["ignore"] = ["fc", "model.fc", "model.markov_head.*", "model.confidence_head.*", "lm_head"]
    config["quantization_config"] = spec
    meta["quantization"]["exclude_modules"].append("lm_head")
    (dest / "config.json").write_text(json.dumps(config))
    (dest / "hf_quant_config.json").write_text(json.dumps(meta))
    with safe_open(src / "model.safetensors", framework="pt") as f:
        names = f.keys()
        weights = {k: f.get_tensor(k) for k in names if not k.startswith("lm_head.")}
    with safe_open(path / "flat_dspark/model.safetensors", framework="pt") as f:
        for name in ("embed_tokens.weight", "lm_head.weight"):
            weights[name] = f.get_tensor(name)
    save_file(weights, dest / "model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--model", type=Path, help="Local unquantized Qwen3-8B")
    cli.add_argument("--kind", choices=("dspark", "dflash", "domino", "jetspec"), default="dspark")
    args = cli.parse_args()
    if args.model is not None:
        quantize(args.path, args.model, args.kind)
    elif args.kind != "dspark":
        cli.error("--model is required to calibrate a draft")
    if args.kind == "dspark":
        body(args.path)

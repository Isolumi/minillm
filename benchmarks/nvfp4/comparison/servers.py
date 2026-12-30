"""Run the SGLang and TensorRT-LLM speculative controls in their own Python environments."""

import argparse
import json
import os
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from benchmarks.nvfp4.comparison import rival, spine_tree

DOMINO_REV = "9a2c3213cbe7b0718805aa92ab1e1404ee028a90"
DSPINE_REV = "bdf1fb7373e72ef19139f66b4b259b9cac49bee6"
DSPINE_PLUGIN = "da98bf5396d4305a3b2c456ae23630db2edabd47"


def checkpoint(path, head):
    if head == "bf16":
        return path / "nv_kv16"
    if head not in ("fp8", "nv4"):
        raise ValueError("Unsupported output precision")
    target = path / ("nv_kv16_head_" + head)
    if json.loads((target / "head.json").read_bytes())["format"] != head:
        raise ValueError("Wrong output head export")
    return target


def sglang_mixed(source):
    """Alias the two fused linears in SGLang's Qwen3 loader without touching the weights."""
    dest = source.with_name(source.name + "_sglang")
    dest.mkdir(exist_ok=True)
    for file in source.iterdir():
        other = dest / file.name
        if file.name not in ("config.json", "hf_quant_config.json"):
            if not other.exists():
                other.symlink_to(file.resolve())
            if not file.samefile(other):
                raise ValueError("Different weights in SGLang export")
            continue
        data = json.loads(file.read_bytes())
        key = "quantization" if file.name == "hf_quant_config.json" else "quantization_config"
        cfg = data[key]
        layers = cfg["quantized_layers"]
        if cfg["quant_algo"] != "MIXED_PRECISION" or layers["lm_head"]["quant_algo"] != "FP8":
            raise ValueError("Expected the mixed FP8 head export")
        for i in range(36):
            for stem, name, parts in (
                ("self_attn", "qkv", ("q", "k", "v")),
                ("mlp", "gate_up", ("gate", "up")),
            ):
                prefix = f"model.layers.{i}.{stem}."
                entries = [layers[prefix + part + "_proj"] for part in parts]
                if entries.count(entries[0]) != len(parts) or entries[0]["quant_algo"] != "NVFP4":
                    raise ValueError("Incompatible quantization in fused projection")
                layers[prefix + name + "_proj"] = entries[0]
        if not other.exists():
            with other.open("x") as out:
                json.dump(data, out, indent=2)
                out.write("\n")
        elif json.loads(other.read_bytes()) != data:
            raise ValueError("SGLang export is out of date")
    return dest


def sglang_generator(model):
    """Time one independent request and keep the engine's speculation counters."""

    def generate(prompt, limit):
        reply = model.generate(
            input_ids=prompt,
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": limit,
                "stop_token_ids": rival.STOP,
            },
        )
        meta = reply["meta_info"]
        if meta["prompt_tokens"] != len(prompt) or meta.get("cached_tokens", 0):
            raise ValueError("Cache reuse or prompt mismatch")
        keys = (
            "cached_tokens",
            "finish_reason",
            "spec_verify_ct",
            "spec_accept_length",
            "completion_tokens",
        )
        return reply["output_ids"], {k: meta[k] for k in keys if k in meta}

    return generate


def sglang(path, length, *, domino=False, spine=None, head="bf16", tree_nodes=None):
    if tree_nodes is not None:
        if spine != "bf16" or length != 15:
            raise ValueError("Use --spine bf16 and the default --length with --tree-nodes")
        # The plugin reads tree options when the workers are imported.
        overlay, tree_env = spine_tree.enable(path, tree_nodes)

    import sglang as sg

    settings = {
        "model_path": str(checkpoint(path, head)),
        "dtype": "bfloat16",
        "skip_tokenizer_init": True,
        "context_length": 1152,
        "max_running_requests": 1,
        "disable_radix_cache": True,
        "mem_fraction_static": 0.85,
        "random_seed": 0,
        "log_level": "info",
        "kv_cache_dtype": "auto",
        "speculative_algorithm": "DSPARK",
        "speculative_draft_model_path": str(path / "flat_dspark"),
        "speculative_draft_model_quantization": "fp8",
        "speculative_dspark_block_size": length,
        "speculative_num_draft_tokens": length + 1,
    }
    if head == "fp8":
        settings["model_path"] = str(sglang_mixed(checkpoint(path, head)))
        settings["quantization"] = "modelopt_mixed"
    if domino:
        # SGLang detects the Domino rollout from this DFlash-format checkpoint.
        settings.pop("speculative_dspark_block_size")
        settings.update(
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=str(path / "flat_domino"),
            speculative_draft_model_quantization="unquant",
        )
    if spine:
        settings.pop("speculative_dspark_block_size")
        settings.update(
            speculative_algorithm="DSPINE",
            speculative_draft_model_path=str(path / "dspine"),
            speculative_draft_model_quantization="unquant",
            page_size=1,
        )
        if tree_nodes is not None:
            settings.update(overlay)
    model = sg.Engine(**settings)

    generate = sglang_generator(model)
    suffix = "" if length == 15 else f"_k{length + 1}"
    if spine:
        settings["plugin_revision"] = DSPINE_PLUGIN
        if tree_nodes is not None:
            suffix = f"_tree{tree_nodes}"
            settings.update(
                plugin_revision=spine_tree.PLUGIN, tree_revision=spine_tree.REVISION, tree=tree_env
            )
        return f"s_nv_kv16_spine_{spine}{suffix}", settings, generate, model
    if domino:
        return "s_nv_kv16_domino", settings, generate, model
    return f"s_nv_kv16_dspark_quantdraft{suffix}", settings, generate, model


@contextmanager
def cublas_head(lm_type, method):
    """Select TRT-LLM's other FP8 GEMM only for the affected 151,936-way head."""
    from torch.nn.modules.module import register_module_module_registration_hook

    selected = set()

    def configure(parent, name, module):
        # Embedding inherits LMHead. Leave it and the rest of the model alone.
        if (
            type(module) is lm_type
            and module.out_features == rival.VOCAB
            and type(getattr(module, "quant_method", None)) is method
        ):
            module.enable_cuda_core = False
            selected.add(id(module))

    with register_module_module_registration_hook(configure):
        yield selected


def trt_dflash2(source):
    """Expose the two pinned BF16 exports in TensorRT-LLM's Qwen3 layout."""
    config = json.loads((source / "config.json").read_bytes())
    if config.get("speculators_model_type") == "dflash2":
        # The H20 export counts the embedding output as hidden state 0.
        # DFlash selects the output of each zero-based transformer layer.
        flash = {
            key: config[key]
            for key in (
                "block_size",
                "mask_token_id",
                "conv_kernel_size",
                "conv_group_size",
                "selector_rank",
                "selector_top_k",
            )
        }
        flash["target_layer_ids"] = [i - 1 for i in config["aux_hidden_state_layer_ids"]]
        config = {
            **config["transformer_layer_config"],
            "architectures": config["architectures"],
            "dtype": config["dtype"],
            "is_causal": not config["sliding_window_non_causal"],
            "dflash_config": flash,
        }
    else:
        if config.get("dtype") is None:
            # Arbora publishes BF16 weights but leaves dtype null.
            config["dtype"] = "bfloat16"
        if config["dflash_config"].get("attention_mode") == "gqa":
            # The Arbora export also includes defaults for the unused MLA
            # architecture. TensorRT-LLM 1.3 reads this one before head_dim
            # and rotates just 64 of the 128 components of each Qwen head.
            config.pop("qk_rope_head_dim", None)
    dest = source.with_name(source.name + "_trt")
    dest.mkdir(exist_ok=True)
    weights = dest / "model.safetensors"
    original = source / weights.name
    if not weights.exists():
        weights.symlink_to(original.resolve())
    if not weights.samefile(original):
        raise ValueError("Different DFlash2 weights in TensorRT-LLM export")
    output = dest / "config.json"
    if not output.exists():
        with output.open("x") as file:
            json.dump(config, file, indent=2)
            file.write("\n")
    elif json.loads(output.read_bytes()) != config:
        raise ValueError("TensorRT-LLM DFlash2 config is out of date")
    return dest


def trt_speculation(path, length, dflash=None):
    """All three 16-position DFlash checkpoints tap the same five Qwen layers."""
    spec = {
        "decoding_type": "DFlash" if dflash else "DSpark",
        "max_draft_len": length,
        "attention_backend": "VANILLA",
        "mask_token_id": 151669,
        "target_layer_ids": [1, 9, 17, 25, 33],
    }
    if dflash is None:
        spec.update(
            speculative_model=str(path / "flat_dspark"),
            block_size=length,
            markov_rank=256,
            markov_head_type="vanilla",
        )
    elif dflash == "zlab":
        from benchmarks.forktree.prepare import CHECKSUMS, verify_files

        directory = path / "flat_dflash"
        verify_files(
            (directory / filename, CHECKSUMS["dflash/" + filename])
            for filename in ("config.json", "model.safetensors")
        )
        spec["speculative_model"] = str(directory)
    else:
        draft = rival.dflash2_settings(path, dflash, length, bf16=True)
        spec["speculative_model"] = str(trt_dflash2(Path(draft["model"])))
    return spec


def trt_feedback(result):
    """Read counters already returned by the PyTorch executor without enabling profiling."""
    feedback = {
        "finish_reason": str(result.outputs[0].finish_reason),
        "cached_tokens": int(getattr(result, "cached_tokens", 0) or 0),
    }
    totals = getattr(result, "spec_dec_totals", None)
    if totals is not None:
        accepted, drafted = map(int, totals)
        if not 0 <= accepted <= drafted:
            raise ValueError("Inconsistent TensorRT-LLM speculation totals")
        feedback.update(accepted_draft_tokens=accepted, drafted_tokens=drafted)
        # Position zero is present once per verification with a nonempty draft.
        counts = getattr(result, "per_pos_drafted", None)
        if counts:
            feedback["spec_verify_ct"] = int(counts[0])
    return feedback


def tensorrt(path, length, *, head="bf16", cublas=False, dflash=None):
    os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    from tensorrt_llm import LLM, SamplingParams

    settings = {
        "model": str(checkpoint(path, head)),
        "dtype": "bfloat16",
        "skip_tokenizer_init": True,
        "tensor_parallel_size": 1,
        "max_batch_size": 1,
        "max_seq_len": 1152,
        "max_num_tokens": 1152,
        "cuda_graph_config": {"batch_sizes": [1]},
        "kv_cache_config": {"enable_block_reuse": False, "free_gpu_memory_fraction": 0.7},
        "generation_config": "trtllm",
        "speculative_config": trt_speculation(path, length, dflash),
    }
    sampling = {
        n: SamplingParams(
            max_tokens=n,
            temperature=0.0,
            top_k=1,
            seed=0,
            end_id=rival.STOP[0],
            pad_id=rival.STOP[1],
            stop_token_ids=rival.STOP[1:],
            detokenize=False,
        )
        for n in (32, 128, 512)
    }
    if cublas:
        from tensorrt_llm._torch.modules.embedding import LMHead
        from tensorrt_llm._torch.modules.linear import FP8QDQLinearMethod

        with cublas_head(LMHead, FP8QDQLinearMethod) as changed:
            model = LLM(**settings)
        if not changed:
            model.shutdown()
            raise ValueError("Did not find the FP8 LM head")
        settings["fp8_lm_head_backend"] = "cublas_scaled_mm"
        settings["fp8_lm_head_count"] = len(changed)
    else:
        model = LLM(**settings)

    def generate(prompt, limit):
        result = model.generate(inputs=prompt, sampling_params=sampling[limit], use_tqdm=False)
        if isinstance(result, list):
            (result,) = result
        if list(result.prompt_token_ids) != prompt:
            raise ValueError("Prompt mismatch")
        reply = result.outputs[0]
        return list(reply.token_ids), trt_feedback(result)

    suffix = "" if length == 15 else f"_k{length}"
    draft = "dspark" if dflash is None else "dflash_" + dflash
    return f"t_nv_kv16_{draft}{suffix}", settings, generate, model


def run(args):
    if args.dflash and args.runtime != "tensorrt_llm":
        raise ValueError("--dflash requires TensorRT-LLM")
    if args.tree_nodes is not None and not args.spine:
        raise ValueError("--tree-nodes requires --spine bf16")
    if args.trt_fp8_cublas and (args.runtime != "tensorrt_llm" or args.lm_head != "fp8"):
        raise ValueError("The cuBLAS override is specific to TensorRT-LLM with --lm-head fp8")
    if (args.domino or args.spine) and args.lm_head != "bf16":
        raise ValueError("These controls require the dense BF16 output projection")
    if (args.domino or args.spine) and args.runtime != "sglang":
        raise ValueError("Domino and DSpine require SGLang")
    if args.domino and args.length != 15:
        raise ValueError("Domino requires a 15-position draft")
    path = args.path.resolve()
    if args.runtime == "sglang":
        name, settings, generate, model = sglang(
            path,
            args.length,
            domino=args.domino,
            spine=args.spine,
            head=args.lm_head,
            tree_nodes=args.tree_nodes,
        )
    else:
        name, settings, generate, model = tensorrt(
            path, args.length, head=args.lm_head, cublas=args.trt_fp8_cublas, dflash=args.dflash
        )
    try:
        if args.lm_head != "bf16":
            name += "_head_" + args.lm_head
            if args.trt_fp8_cublas:
                name += "_cublas"
            target = checkpoint(path, args.lm_head)
            settings["head_export"] = json.loads((target / "head.json").read_bytes())
        settings.update(
            source="nvidia/Qwen3-8B-NVFP4",
            checkpoint_revision=rival.NVREV,
            draft_revision=DSPINE_REV if args.spine else DOMINO_REV if args.domino else rival.DSREV,
            input_tokenizer_revision=rival.REQUEST["revision"],
        )
        environment = {
            "packages": {k: version(k) for k in (args.runtime, "torch", "transformers")},
            "trt_single_process": os.getenv("TLLM_WORKER_USE_SINGLE_PROCESS"),
        }
        if args.dflash == "zlab":
            from benchmarks.forktree.prepare import SOURCES

            settings["draft_source"], settings["draft_revision"], _ = SOURCES["dflash"]
        elif args.dflash:
            record = rival.DFLASH2[args.dflash]
            settings.update(draft_source=record["source"], draft_revision=record["revision"])
        if args.spine:
            for key in ("sglang-dspine", "flashinfer-python", "sglang-kernel"):
                environment["packages"][key] = version(key)
        rival.record(args, name, generate, settings, environment)
    finally:
        model.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", choices=("sglang", "tensorrt_llm"))
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", default=["instructions", "math"])
    cli.add_argument("--lm-head", choices=("bf16", "fp8", "nv4"), default="bf16")
    cli.add_argument("--trt-fp8-cublas", action="store_true")
    cli.add_argument("--length", type=int, choices=(7, 11, 15), default=15)
    cli.add_argument("--tree-nodes", type=int, choices=spine_tree.WIDTHS)
    algorithm = cli.add_mutually_exclusive_group()
    algorithm.add_argument("--dflash", choices=("zlab", *rival.DFLASH2))
    algorithm.add_argument("--domino", action="store_true")
    algorithm.add_argument(
        "--spine", choices=("bf16",), help="Tencent Qwen3 plugin with its supported BF16 draft"
    )
    run(cli.parse_args())

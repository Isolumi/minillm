"""Run the SGLang and TensorRT-LLM speculative controls in their own Python environments."""

import argparse
import os
from importlib.metadata import version
from pathlib import Path

from benchmarks.nvfp4.comparison import rival

DOMINO_REV = "9a2c3213cbe7b0718805aa92ab1e1404ee028a90"
DSPINE_REV = "bdf1fb7373e72ef19139f66b4b259b9cac49bee6"
DSPINE_PLUGIN = "da98bf5396d4305a3b2c456ae23630db2edabd47"


def sglang(path, length, *, domino=False, spine=None):
    import sglang as sg

    settings = {
        "model_path": str(path / "nv_kv16"),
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
    model = sg.Engine(**settings)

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

    suffix = "" if length == 15 else f"_k{length + 1}"
    if spine:
        settings["plugin_revision"] = DSPINE_PLUGIN
        return f"s_nv_kv16_spine_{spine}{suffix}", settings, generate, model
    if domino:
        return "s_nv_kv16_domino", settings, generate, model
    return f"s_nv_kv16_dspark_quantdraft{suffix}", settings, generate, model


def tensorrt(path, length):
    os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    from tensorrt_llm import LLM, SamplingParams

    settings = {
        "model": str(path / "nv_kv16"),
        "dtype": "bfloat16",
        "skip_tokenizer_init": True,
        "tensor_parallel_size": 1,
        "max_batch_size": 1,
        "max_seq_len": 1152,
        "max_num_tokens": 1152,
        "cuda_graph_config": {"batch_sizes": [1]},
        "kv_cache_config": {"enable_block_reuse": False, "free_gpu_memory_fraction": 0.7},
        "generation_config": "trtllm",
        "speculative_config": {
            "decoding_type": "DSpark",
            "speculative_model": str(path / "flat_dspark"),
            "max_draft_len": length,
            "attention_backend": "VANILLA",
            "mask_token_id": 151669,
            "target_layer_ids": [1, 9, 17, 25, 33],
            "block_size": length,
            "markov_rank": 256,
            "markov_head_type": "vanilla",
        },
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
    model = LLM(**settings)

    def generate(prompt, limit):
        result = model.generate(inputs=prompt, sampling_params=sampling[limit], use_tqdm=False)
        if isinstance(result, list):
            (result,) = result
        if list(result.prompt_token_ids) != prompt:
            raise ValueError("Prompt mismatch")
        reply = result.outputs[0]
        return list(reply.token_ids), {"finish_reason": str(reply.finish_reason)}

    suffix = "" if length == 15 else f"_k{length}"
    return f"t_nv_kv16_dspark{suffix}", settings, generate, model


def run(args):
    if (args.domino or args.spine) and args.runtime != "sglang":
        raise ValueError("Domino and DSpine require SGLang")
    if args.domino and args.length != 15:
        raise ValueError("Domino requires a 15-position draft")
    path = args.path.resolve()
    if args.runtime == "sglang":
        name, settings, generate, model = sglang(
            path, args.length, domino=args.domino, spine=args.spine
        )
    else:
        name, settings, generate, model = tensorrt(path, args.length)
    try:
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
    cli.add_argument("--length", type=int, choices=(7, 11, 15), default=15)
    algorithm = cli.add_mutually_exclusive_group()
    algorithm.add_argument("--domino", action="store_true")
    algorithm.add_argument(
        "--spine", choices=("bf16",), help="Tencent Qwen3 plugin with its supported BF16 draft"
    )
    run(cli.parse_args())

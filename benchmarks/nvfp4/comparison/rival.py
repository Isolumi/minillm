"""Run the strongest vLLM sweep configurations in a separate vLLM environment."""

import argparse
import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

if __package__:
    from . import xpress
else:
    import xpress

HERE = Path(__file__).resolve().parent
REQUEST = json.loads((HERE.parents[1] / "baseline/request.json").read_bytes())
NVREV = "ccd10a893cbca613259517c3efe08e151ddf2b8e"
DSREV = "8429d5d3d08f094eaff98bc6f542c96df82bf0a9"
SPINE_REV = "bdf1fb7373e72ef19139f66b4b259b9cac49bee6"
EAGLE_REV = "1bd6def50bb39f63760358017b4ce070929a5fb7"
EAGLE_FILES = {
    "config.json": "84870e0313ac492b78fd0d96de0f1e2958c230a32ca47d0295158f9d3c21981a",
    "model.safetensors": "ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a",
}
DFLASH2 = {
    "zeng": {
        "source": "zeng164/Qwen3-8B-speculator.dflash2-block16-H20",
        "revision": "fcf2d20449fa5086698f5329d756055770db7fed",
        "config.json": "942baabdd83501a9e1ba148064f01e7eb3584b67ca0e9ce351d4925966da96c7",
        "model.safetensors": "526eb795e968850842ba60998b36b3f4a09b2068031ee28b1bf8a34ab956f27b",
    },
    "arbora": {
        "source": "arbora-anon/arbora-qwen3-8b-dflash2-drafter",
        "revision": "ef1fa978d60db1c04434164a954e446d81245fd6",
        "config.json": "bfd907930f3e728674b637d06f26d3e0e5ef1164731c2e66a9eb87ca23da82c4",
        "model.safetensors": "b0167d7452c5f3f3c931e3581a7a04f9df1ab233ee16499b4195bec1058b2adc",
    },
}
STOP = REQUEST["stop_ids"]
VOCAB = 151936
REDUCED = (8192, 16384, 32768, 49152, 65536, 98304)


def arguments(cli):
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--length", type=int, choices=(*range(1, 16), 23, 31), default=15)
    cli.add_argument("--topk", type=int, choices=(128, 256, 512, 1024), default=512)
    cli.add_argument("--precision", choices=("fp8", "nv4_body"), default="fp8")
    cli.add_argument("--matched", action="store_true", help="Load MiniLLM's decoder weights")
    draft = cli.add_mutually_exclusive_group()
    draft.add_argument("--eagle3", action="store_true", help="Use Red Hat's Qwen3-8B EAGLE3 draft")
    draft.add_argument("--dspine", action="store_true", help="Use DSpine with its own BF16 head")
    draft.add_argument("--dflash2", choices=DFLASH2, help="Use a Qwen3-8B DFlash2 checkpoint")
    draft.add_argument("--xpress", action="store_true", help="Use the Qwen3-8B XPress draft")
    cli.add_argument("--xpress-passes", type=int, choices=range(1, 16))
    cli.add_argument("--xpress-topc", type=int, choices=(32, 64, 128, 256, 512, 1024))
    cli.add_argument("--xpress-kernel", choices=xpress.TILES)
    cli.add_argument("--draft-bf16", action="store_true", help="Keep XPress or DFlash2 in BF16")
    cli.add_argument("--shared-head", action="store_true")
    cli.add_argument("--draft-vocab", type=int, choices=REDUCED)
    cli.add_argument(
        "--joint-ranking", action="store_true", help="Rank by both Markov tables and ID"
    )
    cli.add_argument(
        "--draft-head",
        choices=("fp8", "nvfp4"),
        help="Ask vLLM to quantize only the draft copy of a shared BF16 LM head",
    )
    cli.add_argument("--lm-head", choices=("bf16", "fp8", "nv4"), default="bf16")
    cli.add_argument(
        "--backend",
        choices=(
            "auto",
            "b12x",
            "b12x_all",
            "flashinfer_b12x",
            "cutlass",
            "torch",
            "flashinfer_cudnn",
        ),
        default="auto",
        help="Override NVFP4 linears only, except b12x_all which also requests B12X for FP8",
    )
    cli.add_argument(
        "--variant",
        choices=("interactivity", "default", "noasync", "triton_adapt", "infer", "infer_sync"),
        default="interactivity",
    )


def draft_suffix(size, joint):
    return f"{size}_joint" if joint else str(size)


def eagle_settings(directory, length):
    for file, expected in EAGLE_FILES.items():
        with (directory / file).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed EAGLE3 {file}")
    return {"method": "eagle3", "model": str(directory), "num_speculative_tokens": length}


def dflash2_settings(path, key, length, *, bf16=False):
    record = DFLASH2[key]
    directory = path / f"dflash2_{key}"
    for file in ("config.json", "model.safetensors"):
        with (directory / file).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != record[file]:
                raise ValueError(f"Changed DFlash2 {file}")
    # The checkpoint's architecture selects vLLM's DFlash2 model and selector.
    spec = {"method": "dflash", "model": str(directory), "num_speculative_tokens": length}
    if not bf16:
        spec["quantization"] = "fp8"
    return spec


def name_for(args):
    if args.eagle3:
        base = f"v_eagle3_{args.length}"
    elif args.xpress:
        dtype = "bf16" if args.draft_bf16 else "fp8"
        count, topc, tile = xpress_options(args)
        base = f"v_xpress_{count}p_{topc}c_{tile}_{dtype}"
    elif args.dflash2:
        dtype = "bf16" if args.draft_bf16 else "fp8"
        base = f"v_dflash2_{args.dflash2}_{args.length}_{dtype}"
    elif args.dspine:
        base = f"v_spine_{args.length + 1}k16_separate"
    else:
        base = f"v_ds_{args.length}_{args.topk}_{args.precision}"
    if args.variant != "interactivity":
        base += f"_{args.variant}"
    if args.backend != "auto":
        base += f"_{args.backend}"
    if args.lm_head != "bf16":
        base += f"_head_{args.lm_head}"
    if args.matched:
        base += "_matched"
    if args.draft_head:
        base += f"_drafthead_{args.draft_head}"
    if args.draft_vocab:
        base += f"_vocab_{draft_suffix(args.draft_vocab, args.joint_ranking)}"
    return f"{base}_shared" if args.shared_head else base


def xpress_options(args):
    return args.xpress_passes or 6, args.xpress_topc or 256, args.xpress_kernel or "split"


def selected(args, **options):
    if args.dspine and args.length not in (15, 23, 31):
        raise ValueError("Use a DSpine draft with 15, 23 or 31 guesses")
    if not args.dspine and args.length > 15:
        raise ValueError("Only the extended DSpine configurations support more than 15 guesses")
    if args.draft_bf16 and not (args.dflash2 or args.xpress):
        raise ValueError("Choose an XPress or DFlash2 checkpoint to keep its draft in BF16")
    if args.xpress and args.length != 15:
        raise ValueError("The XPress mixer requires one anchor and 15 guesses")
    if not args.xpress and (args.xpress_passes or args.xpress_topc or args.xpress_kernel):
        raise ValueError("XPress tuning requires --xpress")
    if args.eagle3 or args.dspine or args.dflash2 or args.xpress:
        if (
            args.joint_ranking
            or args.draft_vocab
            or args.draft_head
            or args.shared_head
            or args.precision != "fp8"
            or args.topk != 512
            or args.variant == "triton_adapt"
        ):
            raise ValueError("Use the draft's own settings with EAGLE3, DSpine, XPress or DFlash2")
        if args.xpress:
            options.update(xpress_config=xpress_options(args), draft_bf16=args.draft_bf16)
        elif args.dflash2:
            options.update(dflash2=args.dflash2, draft_bf16=args.draft_bf16)
        else:
            options["eagle3" if args.eagle3 else "dspine"] = True
    if args.joint_ranking:
        if not args.draft_vocab:
            raise ValueError("Joint ranking requires a reduced vocabulary")
        options["joint_ranking"] = True
    if args.draft_vocab:
        if args.shared_head or args.precision != "fp8":
            raise ValueError("A reduced vocabulary requires its own FP8-draft checkpoint")
        options["draft_vocab"] = args.draft_vocab
    if args.shared_head:
        if args.precision != "fp8":
            raise ValueError("Only the FP8 draft was exported without an output head")
        options["shared_head"] = True
    if args.draft_head:
        if not args.shared_head or args.lm_head != "bf16":
            raise ValueError("Draft-only head quantization requires a shared BF16 head")
        options["draft_head"] = args.draft_head
    if args.lm_head != "bf16":
        options["lm_head"] = args.lm_head
    if args.matched:
        options["matched"] = True
    return load(
        args.path.resolve(),
        args.length,
        args.precision,
        topk=args.topk,
        variant=args.variant,
        backend=args.backend,
        **options,
    )


def load(
    path,
    draft_length,
    precision,
    *,
    topk=512,
    counters=False,
    limits=(32, 128, 512),
    variant="interactivity",
    backend="auto",
    lm_head="bf16",
    shared_head=False,
    draft_head=None,
    draft_vocab=None,
    joint_ranking=False,
    matched=False,
    eagle3=False,
    dspine=False,
    dflash2=None,
    xpress_config=None,
    draft_bf16=False,
    capacity=1152,
    trace=False,
):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    draft = "shared_dspark" if shared_head else "flat_dspark"
    if draft_vocab:
        draft = f"vocab_dspark_{draft_suffix(draft_vocab, joint_ranking)}"
        selection = json.loads((path / draft / "selection.json").read_bytes())
        if (
            selection["draft_vocab_size"] != draft_vocab
            or selection.get("joint_ranking", False) != joint_ranking
        ):
            raise ValueError("Wrong draft vocabulary")
    target = path / ("nv_kv16" if lm_head == "bf16" else f"nv_kv16_head_{lm_head}")
    if matched:
        target = target.with_name(target.name + "_matched")
    if eagle3:
        spec = eagle_settings(path / "eagle3", draft_length)
        revision = EAGLE_REV
    elif xpress_config:
        spec = xpress.setup(path, *xpress_config, bf16=draft_bf16)
        revision = xpress.REVISION
    elif dflash2:
        spec = dflash2_settings(path, dflash2, draft_length, bf16=draft_bf16)
        revision = DFLASH2[dflash2]["revision"]
    elif dspine:
        # vLLM dispatches the DFlash loader by the draft's architecture.
        spec = {
            "method": "dflash",
            "model": str(path / f"dspine_head_{draft_length + 1}"),
            "num_speculative_tokens": draft_length,
        }
        revision = SPINE_REV
    else:
        spec = {
            "method": "dspark",
            "model": str(path / (draft if precision == "fp8" else "spark4body")),
            "num_speculative_tokens": draft_length,
            "dspark_draft_topk": topk,
            "quantization": "fp8" if precision == "fp8" else "modelopt_fp4",
        }
        revision = DSREV
    settings = {
        "model": str(target),
        "dtype": "bfloat16",
        "kv_cache_dtype": "auto",
        "max_model_len": capacity,
        "max_num_seqs": 1,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.85,
        "generation_config": "vllm",
        "disable_log_stats": not counters,
        "seed": 0,
        "skip_tokenizer_init": True,
        "performance_mode": "interactivity",
        "speculative_config": spec,
    }
    if draft_head:
        settings["speculative_config"]["draft_lm_head_quantization"] = draft_head
    if variant == "default":
        del settings["performance_mode"]
    elif variant == "noasync":
        settings["async_scheduling"] = False
    elif variant == "triton_adapt":
        settings["attention_backend"] = "TRITON_ATTN"
        settings["speculative_config"]["enable_adaptive_verification"] = True
    elif variant in ("infer", "infer_sync"):
        settings["attention_backend"] = "FLASHINFER"
        if variant == "infer_sync":
            settings["async_scheduling"] = False
    elif variant != "interactivity":
        raise ValueError(f"Unexpected vLLM variant {variant}")
    if backend == "b12x_all":
        settings["linear_backend"] = "b12x"
    elif backend != "auto":
        settings["kernel_config"] = {"linear_backend_per_quant": {"nvfp4_w4a4": backend}}
    if counters:
        settings["per_request_spec_decode_metrics"] = "summary"
    if trace:
        settings["enable_trace_replay"] = True
    model = LLM(**settings)
    sampling = {
        n: SamplingParams(temperature=0.0, max_tokens=n, stop_token_ids=STOP, detokenize=False)
        for n in limits
    }

    def generate(prompt, limit, *, decisions=None):
        params = sampling[limit]
        if decisions is not None:
            if not trace or not 1 <= len(decisions) <= limit:
                raise ValueError("Invalid diagnostic trace")
            params = SamplingParams(
                temperature=0.0,
                max_tokens=limit,
                trace_decode_token_ids=decisions,
                detokenize=False,
            )
        response = model.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
        if response.num_cached_tokens or list(response.prompt_token_ids) != prompt:
            raise ValueError("Cache reuse or prompt mismatch")
        reply = response.outputs[0]
        metadata = {
            "cached_tokens": response.num_cached_tokens,
            "finish_reason": reply.finish_reason,
        }
        if counters:
            stats = response.metrics
            spec = reply.spec_decode_metrics
            if stats is None or spec is None:
                raise ValueError("Missing vLLM request metrics")
            metadata.update(
                histogram=spec.histogram,
                ttft_ms=1000 * stats.first_token_latency,
                decode_ms=1000 * (stats.last_token_ts - stats.first_token_ts),
            )
        return list(reply.token_ids), metadata

    info = dict(
        settings,
        source="nvidia/Qwen3-8B-NVFP4",
        checkpoint_revision=NVREV,
        draft_revision=revision,
        input_tokenizer_revision=REQUEST["revision"],
    )
    if draft_vocab:
        info["draft_vocabulary"] = selection
    if xpress_config:
        info["draft_source"] = xpress.SOURCE
        info["xpress_passes"] = xpress_config[0]
        info["xpress_kernel"] = xpress.TILES[xpress_config[2]]
    if dflash2:
        info["draft_source"] = DFLASH2[dflash2]["source"]
    if dspine:
        info["draft_has_bf16_head"] = True
    if matched:
        info["decoder"] = json.loads((target / "matched.json").read_bytes())
    if shared_head:
        info["shared_head"] = True
    if lm_head != "bf16":
        info["head_export"] = json.loads((target / "head.json").read_bytes())
    return generate, info, model


def measure(rows, limit, generate, *, native_timer=False):
    results = []
    for row in rows:
        prompt = row["prompt"]
        start = time.perf_counter()
        output, feedback = generate(prompt, limit)
        elapsed = (time.perf_counter() - start) * 1000
        if native_timer:
            # The native clock includes the entire request, from formatted
            # IDs through completion. Only pipe transport sits outside it.
            native = feedback.pop("native_ms")
            if not 0 < native <= elapsed:
                raise ValueError("Native timer outside the measured request")
            feedback["roundtrip_ms"] = elapsed
            elapsed = native
        stop = output.pop() if output and output[-1] in STOP else None
        if (
            feedback.get("cached_tokens", 0)
            or set(output).intersection(STOP)
            or len(output) + int(stop is not None) > limit
            or (stop is None and len(output) != limit)
        ):
            raise ValueError("Expected the terminal ID or the token limit")
        results.append(
            dict(
                index=row["index"],
                prompt_length=len(prompt),
                output_ids=output,
                terminal_id=stop,
                total_ms=elapsed,
                **feedback,
            )
        )
    return results


def record(
    args, name, generate, settings, environment, *, inputs_file=None, native_timer=False
):
    """Time warmed, independent requests with the same boundaries in every runtime."""
    inputs = json.loads((inputs_file or args.path / "data.json").read_bytes())
    warm = [REQUEST["ids"], *json.loads((HERE / "warmup.json").read_bytes())]
    args.out.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        path = args.out / f"{name}.{group}.results.json"
        if path.exists():
            raise FileExistsError(path)
        rows = inputs[group]
        limit = 128 if group == "short" else 512
        prompts, budget = warm, 128 if group == "short" else 32
        if group.endswith("math") and group.replace("math", "instructions") in args.groups:
            prompts = []
        elif group == "math64":
            prompts = [x["prompt"] for x in rows[:2]]
        elif group == "format":
            prompts = warm[1:]
        for prompt in prompts:
            generate(prompt, budget)
        records = measure(rows, limit, generate, native_timer=native_timer)
        inputs_json = json.dumps([(x["index"], x["prompt"]) for x in rows], separators=(",", ":"))
        trial = {
            "engine": name,
            "group": group,
            "configuration": settings,
            "environment": environment,
            "greedy": True,
            "thinking": False,
            "batch_size": 1,
            "context": 1152,
            "stop_ids": STOP,
            "limit": limit,
            "prefix_reuse": False,
            "input_sha": hashlib.sha256(inputs_json.encode()).hexdigest(),
            "warmups": len(prompts),
            "warmup_limit": budget,
            "rows": records,
        }
        with path.open("x") as file:
            json.dump(trial, file, allow_nan=False)
        print(group, len(records), flush=True)


def run(args):
    generate, settings, _ = selected(args)
    environment = {
        "mp": os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"],
        "packages": {k: version(k) for k in ("vllm", "torch", "triton", "flashinfer-python")},
    }
    record(args, name_for(args), generate, settings, environment, inputs_file=args.inputs_file)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument(
        "--inputs-file", type=Path, help="Change prompts while retaining the original model paths"
    )
    cli.add_argument("--groups", nargs="+", default=["instructions", "math"])
    run(cli.parse_args())

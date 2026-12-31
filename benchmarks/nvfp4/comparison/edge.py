"""Run prebuilt TensorRT Edge-LLM speculative decoders on identical IDs."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from benchmarks.nvfp4.comparison import rival, servers

DRAFT_REVISIONS = {
    "dspark": rival.DSREV,
    "domino": servers.DOMINO_REV,
    "dflash": "9b41424b7109f9c5413454f481b09a82b85333f4",
    "jetspec": "020a198caefde24a2891ad827cba7fb977ccdc36",
}


def draft_settings(args):
    """Read the selected algorithm and limits from the actual serialized engines."""
    base = json.loads((args.engine / "base_config.json").read_bytes())
    draft = json.loads((args.engine / "draft_config.json").read_bytes())
    kind = base["spec_decode_type"]
    if (
        kind not in DRAFT_REVISIONS
        or draft["spec_decode_type"] != kind
        or base["engine_role"] != "base"
        or draft["engine_role"] != "draft"
    ):
        raise ValueError("Expected matching target and draft engines with a known draft revision")
    if not 1 <= args.width <= base["builder_config"]["max_spec_verify_tokens"] or args.topk < 1:
        raise ValueError("Invalid verification width or draft top-k")
    # Zero in the records denotes letting Edge-LLM use its native block length.
    proposal = args.proposal_tokens
    if proposal is None:
        proposal = 15 if kind == "dspark" else 0
    if not 0 <= proposal <= draft["builder_config"]["max_spec_draft_tokens"]:
        raise ValueError("Draft length exceeds the engine capacity")
    return kind, proposal


def load(args, *, counters=False):
    from tensorrt_edgellm import runtime as rt

    kind, proposal = draft_settings(args)
    rt.set_profiling_enabled(counters)
    cache = rt.ContextCacheConfig()
    cache.enabled = False
    runtime = rt.LLMRuntime(
        engine_dir=str(args.engine.resolve()),
        multimodal_engine_dir="",
        lora_weights_map={},
        draft_top_k=args.topk,
        draft_step=None,
        proposal_tokens=proposal or None,
        verify_tokens=args.width,
        context_cache_config=cache,
        checkpoint_dir=str(args.checkpoint.resolve()),
        draft_checkpoint_dir=str(args.draft.resolve()),
    )
    graph = runtime.capture_decoding_cuda_graph()
    if not runtime.has_draft_model() or not graph:
        raise ValueError("Expected a draft model and a captured CUDA graph")

    def generate(prompt, limit):
        request = rt.LLMGenerationRequest()
        request.requests = [rt.Request()]
        request.pre_tokenized_input_ids = [prompt]
        request.skip_special_tokens = False
        request.enable_thinking = False
        request.apply_chat_template = False
        request.add_generation_prompt = False
        request.spec_proposal_sampling = rt.SpecProposalSampling.GREEDY
        request.temperature = 1.0
        request.top_k = 1
        request.top_p = 1.0
        request.max_generate_length = limit
        request.context_cache_lookup_policy = rt.ContextCacheLookupPolicy.BYPASS
        result = runtime.handle_request(request)
        if result.prompt_token_counts != [len(prompt)] or any(result.reused_prompt_token_counts):
            raise ValueError("Cache reuse or prompt mismatch")
        reason = result.finish_reasons[0]
        if reason not in (rt.FinishReason.END_ID, rt.FinishReason.LENGTH):
            raise ValueError(f"Unexpected finish reason {reason}")
        return list(result.output_ids[0]), {"cached_tokens": 0, "finish_reason": reason.name}

    settings = {
        "engine": args.engine.name,
        "draft_top_k": args.topk,
        "verify_tokens": args.width,
        "proposal_tokens": proposal,
        "graph": graph,
        "prefix_reuse": False,
        "source": "nvidia/Qwen3-8B-NVFP4",
        "checkpoint_revision": rival.NVREV,
        "input_tokenizer_revision": rival.REQUEST["revision"],
        "draft_revision": DRAFT_REVISIONS[kind],
    }
    return generate, settings, runtime


def name_for(args):
    kind, proposal = draft_settings(args)
    name = args.engine.name
    # Preserve the existing DSpark names and make the other drafts explicit
    # even if the engine directory is just named after the verification width.
    if kind != "dspark" and not name.startswith(kind + "_"):
        name = f"{kind}_{name}"
    return f"edge_{name}_{args.width}-{args.topk}-{proposal}"


def snapshot(runtime):
    stats = runtime.get_spec_decode_generation_metrics()
    return {
        "passes": stats.total_iterations,
        "proposed": stats.total_proposed_draft_tokens,
        "accepted": stats.total_accepted_draft_tokens,
        "generated": stats.total_generated_tokens,
    }


def replay(batch, cases, settings, generate, runtime):
    inputs = json.dumps([(r["index"], r["prompt"]) for r in cases], separators=(",", ":"))
    if (
        batch["input_sha"] != hashlib.sha256(inputs.encode()).hexdigest()
        or batch["configuration"] != settings
        or batch["prefix_reuse"]
        or batch["limit"] != 512
    ):
        raise ValueError("Unexpected Edge-LLM workload or configuration")
    before = snapshot(runtime)
    decisions = 0
    for case, row in zip(cases, batch["rows"], strict=True):
        ids, _ = generate(case["prompt"], batch["limit"])
        stop = row["terminal_id"]
        if row["index"] != case["index"] or ids != row["output_ids"] + (
            [] if stop is None else [stop]
        ):
            raise ValueError("Edge-LLM metrics replay changed the greedy reply")
        decisions += len(ids) - 1
    delta = {k: v - before[k] for k, v in snapshot(runtime).items()}
    if not 0 < delta["passes"] <= decisions or not 0 <= delta["accepted"] <= delta["proposed"]:
        raise ValueError(f"Unexpected Edge-LLM counters {delta}")
    return {
        "matched_requests": len(cases),
        "returned_decisions_after_prefill": decisions,
        "decisions_per_pass": decisions / delta["passes"],
        "raw": delta,
    }


def run(args):
    generate, settings, runtime = load(args, counters=bool(args.replay))
    name = name_for(args)
    if args.replay:
        generate(rival.REQUEST["ids"], 32)
        data = json.loads((args.path / "data.json").read_bytes())
        groups = {}
        for path in args.replay:
            raw = path.read_bytes()
            batch = json.loads(raw)
            group = batch["group"]
            if batch["engine"] != name or group in groups:
                raise ValueError("Wrong engine or duplicated group")
            result = replay(batch, data[group], settings, generate, runtime)
            groups[group] = dict(result, trial_sha=hashlib.sha256(raw).hexdigest())
        with args.out.open("x") as f:
            json.dump({"policy": name, "groups": groups}, f, indent=2, allow_nan=False)
            f.write("\n")
        return
    packages = {k: version(k) for k in ("tensorrt-edgellm", "tensorrt-cu13")}
    rival.record(args, name, generate, settings, {"packages": packages})


def arguments(cli):
    for key in ("path", "out", "engine", "checkpoint", "draft"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--width", type=int, default=32)
    cli.add_argument("--topk", type=int, default=6)
    cli.add_argument(
        "--proposal-tokens", type=int, help="0 for native length, default 15 on DSpark"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument("--groups", nargs="+", default=["instructions", "math"])
    cli.add_argument("--replay", nargs="+", type=Path, help="Collect counters on previous trials")
    run(cli.parse_args())

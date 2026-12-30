"""Replay the selected vLLM run with acceptance counters outside the timed comparison."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.nvfp4.comparison import rival

PREFIX = "vllm:spec_decode_num_"


def counters(model):
    values = {}
    for metric in model.get_metrics():
        if metric.name.startswith(PREFIX) and not metric.name.endswith("_per_pos"):
            name = metric.name.removeprefix(PREFIX)
            values[name] = values.get(name, 0) + metric.value
    return values


def check_inputs(batch, cases, settings):
    config = batch["configuration"]
    for key in ("input_tokenizer_revision", "checkpoint_revision", "draft_revision"):
        if config[key] != settings[key]:
            raise ValueError(f"Changed {key}")
    trial, replay = config["speculative_config"], settings["speculative_config"]
    if trial.get("method") != replay["method"]:
        raise ValueError("Changed method")
    required = {"num_speculative_tokens"}
    if replay["method"] == "dspark":
        required.update(("dspark_draft_topk", "quantization"))
    # Check every method-specific option. A relocated model can have the
    # same checked revision and different absolute paths across launches.
    for key in sorted((required | trial.keys() | replay.keys()) - {"model", "method"}):
        if key not in trial or key not in replay or trial[key] != replay[key]:
            raise ValueError(f"Changed {key}")
    for key in (
        "async_scheduling",
        "attention_backend",
        "performance_mode",
        "linear_backend",
        "kernel_config",
        "head_export",
        "shared_head",
        "draft_has_bf16_head",
        "draft_source",
        "xpress_passes",
        "xpress_kernel",
        "draft_vocabulary",
        "decoder",
    ):
        if config.get(key) != settings.get(key):
            raise ValueError(f"Changed {key}")
    ids = json.dumps([(r["index"], r["prompt"]) for r in cases], separators=(",", ":"))
    if hashlib.sha256(ids.encode()).hexdigest() != batch["input_sha"]:
        raise ValueError("Different prompts")


def replay(args):
    inputs = json.loads((args.path / "data.json").read_bytes())
    generate, settings, model = rival.selected(args, counters=True)
    generate(rival.REQUEST["ids"], 32)
    results = {}
    for path in args.files:
        raw = path.read_bytes()
        batch = json.loads(raw)
        group = batch["group"]
        if group in results:
            raise ValueError("Duplicate group")
        if batch["engine"] != rival.name_for(args):
            raise ValueError("Wrong checkpoint, draft depth or engine variant")
        cases = inputs[group]
        check_inputs(batch, cases, settings)
        before = counters(model)
        decisions = 0
        histogram = [0] * (1 + args.length)
        ttft_ms = decode_ms = 0.0
        for case, row in zip(cases, batch["rows"], strict=True):
            ids, details = generate(case["prompt"], batch["limit"])
            stop = row["terminal_id"]
            expected = row["output_ids"] + ([] if stop is None else [stop])
            if case["index"] != row["index"] or ids != expected:
                raise ValueError(f"Counter run diverged at {group} {case['index']}")
            decisions += len(ids) - 1
            for i, n in enumerate(details["histogram"]):
                histogram[i] += n
            ttft_ms += details["ttft_ms"]
            decode_ms += details["decode_ms"]
        delta = {k: v - before.get(k, 0) for k, v in counters(model).items()}
        if not delta.get("drafts") or not 0 <= delta["accepted_tokens"] <= delta["draft_tokens"]:
            raise ValueError(f"Unexpected vLLM counters {delta}")
        if sum(histogram) != delta["drafts"]:
            raise ValueError(f"Per-request and global draft counts disagree: {histogram} {delta}")
        # vLLM can count speculative positions past the stop in the last
        # pass. Keep its raw metrics separate from actually returned IDs.
        results[group] = {
            "trial_sha": hashlib.sha256(raw).hexdigest(),
            "matched_requests": len(cases),
            "returned_decisions_after_prefill": decisions,
            "decisions_per_draft": decisions / delta["drafts"],
            "accepted_histogram": histogram,
            "instrumented_mean_ttft_ms": ttft_ms / len(cases),
            "instrumented_core_decode_ms_per_draft": decode_ms / delta["drafts"],
            "raw": delta,
        }
        print(group, results[group], flush=True)
    report = {
        "policy": rival.name_for(args),
        "groups": results,
    }
    with args.out.open("x") as dest:
        dest.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    rival.arguments(cli)
    cli.add_argument("files", nargs="+", type=Path)
    replay(cli.parse_args())

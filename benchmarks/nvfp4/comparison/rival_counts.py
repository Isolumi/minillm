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
    for key in ("num_speculative_tokens", "dspark_draft_topk", "quantization", "method"):
        if config["speculative_config"][key] != settings["speculative_config"][key]:
            raise ValueError(f"Changed {key}")
    ids = json.dumps([(r["index"], r["prompt"]) for r in cases], separators=(",", ":"))
    if hashlib.sha256(ids.encode()).hexdigest() != batch["input_sha"]:
        raise ValueError("Different prompts")


def replay(args):
    inputs = json.loads((args.path / "data.json").read_bytes())
    generate, settings, model = rival.load(
        args.path.resolve(), args.length, args.precision, topk=args.topk, counters=True
    )
    generate(rival.REQUEST["ids"], 32)
    results = {}
    for path in args.files:
        raw = path.read_bytes()
        batch = json.loads(raw)
        group = batch["group"]
        if group in results:
            raise ValueError("Duplicate group")
        cases = inputs[group]
        check_inputs(batch, cases, settings)
        before = counters(model)
        decisions = 0
        for case, row in zip(cases, batch["rows"], strict=True):
            ids, _ = generate(case["prompt"], batch["limit"])
            stop = row["terminal_id"]
            expected = row["output_ids"] + ([] if stop is None else [stop])
            if case["index"] != row["index"] or ids != expected:
                raise ValueError(f"Counter run diverged at {group} {case['index']}")
            decisions += len(ids) - 1
        delta = {k: v - before.get(k, 0) for k, v in counters(model).items()}
        if not delta.get("drafts") or not 0 <= delta["accepted_tokens"] <= delta["draft_tokens"]:
            raise ValueError(f"Unexpected vLLM counters {delta}")
        # vLLM can count speculative positions past the stop in the last
        # pass. Keep its raw metrics separate from actually returned IDs.
        results[group] = {
            "trial_sha": hashlib.sha256(raw).hexdigest(),
            "matched_requests": len(cases),
            "returned_decisions_after_prefill": decisions,
            "decisions_per_draft": decisions / delta["drafts"],
            "raw": delta,
        }
        print(group, results[group], flush=True)
    report = {
        "policy": f"v_ds_{args.length}_{args.topk}_{args.precision}",
        "groups": results,
    }
    with args.out.open("x") as dest:
        dest.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--length", type=int, choices=range(1, 16), default=15)
    cli.add_argument("--topk", type=int, choices=(128, 256, 512, 1024), default=512)
    cli.add_argument("--precision", choices=("fp8", "nv4_body"), default="fp8")
    cli.add_argument("files", nargs="+", type=Path)
    replay(cli.parse_args())

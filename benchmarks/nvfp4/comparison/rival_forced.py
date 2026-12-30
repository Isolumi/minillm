"""Ask vLLM's trace replay sampler to walk MiniLLM's fixed FP16 continuations.

The target and DSpark still run. The trace replaces the verifier decision before
commit. Timings include diagnostic work and never enter the throughput race.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from . import rival, rival_counts

GROUPS = ("instructions", "math")


def sequences(batch, cases, group, trial):
    """Validate in the rival's Python environment without importing the GPU engine."""
    if trial["environment"]["model_revision"] != rival.REQUEST["revision"] or trial["policies"] != {
        "reference": None
    }:
        raise ValueError("Expected unquantized FP16 reference")
    gold = trial["groups"][group]
    if (
        batch["group"] != group
        or gold["input_sha"] != batch["input_sha"]
        or gold["limit"] != batch["limit"]
        or batch["limit"] != 512
    ):
        raise ValueError("Trace and timed requests differ")
    for case, live, saved in zip(cases, batch["rows"], gold["rows"]["reference"], strict=True):
        if not case["index"] == live["index"] == saved["index"]:
            raise ValueError("Changed request order")
        traces = []
        for row in (live, saved):
            stop, visible = row["terminal_id"], row["output_ids"]
            if (
                set(visible).intersection(rival.STOP)
                or (stop is None and len(visible) != 512)
                or (stop is not None and (stop not in rival.STOP or len(visible) >= 512))
            ):
                raise ValueError("Unexpected stop or cap in trace")
            traces.append(visible + ([] if stop is None else [stop]))
        yield case["prompt"], *traces


def replay(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    reference = args.reference.read_bytes()
    trial = json.loads(reference)
    inputs = json.loads((args.path / "data.json").read_bytes())
    name = rival.name_for(args)
    generate, settings, model = rival.selected(args, counters=True, trace=True)
    generate(rival.REQUEST["ids"], 32)
    results = {}
    for group in GROUPS:
        raw = (args.timed / f"{name}.{group}.results.json").read_bytes()
        batch = json.loads(raw)
        if batch["engine"] != name:
            raise ValueError("Unexpected vLLM configuration")
        rival_counts.check_inputs(batch, inputs[group], settings)
        tasks = list(sequences(batch, inputs[group], group, trial))
        # Compare the same stream with the diagnostic flag off and on.
        # vLLM can count accepted proposals past an early EOS in normal
        # mode, so check the number of passes as well as returned tokens.
        controls = []
        for i in (0, len(tasks) // 2, len(tasks) - 1):
            prompt, live, _ = tasks[i]
            free, a = generate(prompt, 512)
            forced, b = generate(prompt, 512, decisions=live)
            passes = sum(a["histogram"])
            if free != live or forced != live or sum(b["histogram"]) != passes:
                raise ValueError(f"Trace replay changed vLLM's own reply or passes at {group} {i}")
            controls.append(passes)
        before = rival_counts.counters(model)
        start = time.perf_counter()
        decisions = drafts = 0
        for prompt, _, ids in tasks:
            result, meta = generate(prompt, 512, decisions=ids)
            if ids != result:
                raise ValueError("Failed to reproduce reference trace including terminal token")
            decisions += len(result) - 1
            drafts += sum(meta["histogram"])
        duration = time.perf_counter() - start
        after = rival_counts.counters(model)
        if not (0 < drafts <= decisions) or after["drafts"] - before.get("drafts", 0) != drafts:
            raise ValueError("Inconsistent pass counts")
        results[group] = {
            "trial_sha": hashlib.sha256(raw).hexdigest(),
            "checked_own_pass_counts": controls,
            "requests": len(tasks),
            "decisions_after_prefill": decisions,
            "passes": drafts,
            "decisions_per_pass": decisions / drafts,
            "wall_seconds_with_override": duration,
        }
        print(group, results[group], flush=True)
    report = {
        "policy": name,
        "reference_sha": hashlib.sha256(reference).hexdigest(),
        "forced": "FP16 reference decisions including stops. vLLM trace replay with counters.",
        "groups": results,
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    rival.arguments(cli)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--timed", type=Path, required=True)
    replay(cli.parse_args())

"""Require matching prompts, stable greedy decisions per target, and paired timings."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path

from benchmarks.forktree.report import compare, signature
from benchmarks.pctree.markov import DEPTH, WIDTH
from benchmarks.pctree.report import GROUPS, aligned
from minillm.tokenizer import DEFAULT_MODEL

from .benchmark import CONTROL, FORK, HERE, MODES, POLICIES


def throughput_factors(before, after):
    """Factor a measured speedup using each run's own committed path and stops."""

    def decode_share(row):
        return row["passes"] * row["pass_ms"] / (1000 * row["seconds"])

    # Visible tokens / second = decisions per pass / seconds per pass
    # times the decode share of wall time and visible tokens per decision.
    # Prefill produces the first token. A cap hit omits the final stop.
    factors = {
        "progress": after["decisions_per_pass"] / before["decisions_per_pass"],
        "pass_cost": before["pass_ms"] / after["pass_ms"],
        "decode_share": decode_share(after) / decode_share(before),
        "visible_per_decision": (after["visible_tokens"] / after["decisions"])
        / (before["visible_tokens"] / before["decisions"]),
    }
    if not math.isclose(math.prod(factors.values()), after["tokens_s"] / before["tokens_s"]):
        raise ValueError("Pass accounting does not reproduce measured throughput")
    return factors


def validate(trials, control):
    matched = {}
    for trial in trials:
        names = trial["policies"]
        if list(names) == ["reference"]:
            continue
        if CONTROL not in names or any(names[k] != POLICIES.get(k) for k in names):
            raise ValueError("Expected the compact control and known NVFP4 policies")
        for group, batch in trial["groups"].items():
            if set(batch["rows"]) != set(names):
                raise ValueError("Incomplete trial")
            rows = batch["rows"][CONTROL]
            if group in control:
                saved = control[group]
                if (
                    batch["input_sha"] != saved["input_sha"]
                    or signature(rows) != saved["reply_and_path_sha"]
                ):
                    raise ValueError(f"Archived FP8 control changed on {group}")
                matched[group] = len(rows)
            expected = {}
            for policy, outputs in batch["rows"].items():
                # The target can change the output. The drafter cannot.
                target = (
                    MODES[policy][0],
                    POLICIES[policy].get("output_rank"),
                    POLICIES[policy].get("attention_warps"),
                    POLICIES[policy].get("reduced_first", False),
                )
                baseline = expected.setdefault(target, outputs)
                # A pass may commit one final target decision after all
                # draft positions. Prompt copies can fill the entire tree.
                bound = min(WIDTH, POLICIES[policy].get("draft_depth", DEPTH) + 1)
                for row, other in zip(outputs, baseline, strict=True):
                    if any(row[k] != other[k] for k in ("index", "output_ids", "terminal_id")):
                        raise ValueError(f"Draft changed a target decision in {group}")
                    counts, copies = row["block_lengths"], row["lookup_rounds"]
                    n = len(row["output_ids"]) + (row["terminal_id"] is not None)
                    if sum(counts) + 1 != n or len(copies) != len(counts):
                        raise ValueError("Pass accounting does not match output")
                    if any(
                        not 1 <= c <= (WIDTH if b else bound)
                        for c, b in zip(counts, copies, strict=True)
                    ):
                        raise ValueError("Impossible number of decisions")
    return matched


def report(files, fork, model, *, steps=None):
    trials = [json.loads(file.read_bytes()) for file in files]
    control = json.loads((HERE / "control.json").read_bytes())["groups"]
    matched = validate(trials, control)
    result = compare(files, fork, model)
    result["archived_control_matches"] = matched
    result["paired"] = {}
    for group, names in GROUPS.items():
        policies = result["timing"].get(group, {})
        out = {}
        for policy in policies:
            if policy == "reference":
                continue
            if policy != CONTROL:
                change = aligned(trials, names, CONTROL, policy)
                if change is None:
                    raise ValueError("No matched control")
                out[policy] = {k: change[k] for k in ("baseline", "change_pct", "paired_95")}
                out[policy]["factors"] = throughput_factors(change["baseline"], change["mean"])
            policies[policy].pop("vs", None)
        if out:
            result["paired"][group] = out
    if steps:
        if len(steps) < 2 or len(set(steps)) != len(steps):
            raise ValueError("Specify at least two distinct policies for the progression")
        result["steps"] = []
        for before, after in pairwise(steps):
            delta = aligned(trials, GROUPS["mixed"], before, after)
            if delta is None:
                raise ValueError(f"No shared primary trial for {before} and {after}")
            factors = throughput_factors(delta["baseline"], delta["mean"])
            result["steps"].append({"from": before, "to": after, "factors": factors, **delta})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", nargs="+", type=Path)
    cli.add_argument("--fork", type=Path, default=FORK)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--steps",
        nargs="+",
        choices=tuple(MODES),
        help="Compare successive configurations on the same launches of the primary mix",
    )
    args = cli.parse_args()
    data = report(args.files, args.fork, args.model, steps=args.steps)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

"""Grade one three-bit comparison or two opposite-order launches offline."""

import argparse
import json
from pathlib import Path

from benchmarks.forktree.data import WORK, cases
from minillm.tokenizer import DEFAULT_MODEL

from ..comparison import paired, protocol, report
from .three import CONTROL, SUITES, sha

BOTH = (CONTROL, "all")


def collect(trials, reference, prompts):
    """Require matching requested work and deterministic paths before averaging."""
    first = trials[0]
    suite = first["suite"]
    if len(trials) > 2 or (len(trials) == 2 and {t["offset"] for t in trials} != {0, 1}):
        raise ValueError("Use one launch or two opposite offsets")
    fields = ("three_fit_sha", "three_sha", "nvfp4_sha", "model_revision")
    dual = first["environment"]["dual_tables"]
    fixed = first["environment"].get("fixed_table", False)
    if type(dual) is not bool or type(fixed) is not bool or dual == fixed:
        raise ValueError("Expected either a dual or a fixed table")
    for trial in trials:
        env = trial["environment"]
        if (
            trial["suite"] != suite
            or set(trial["groups"]) != set(SUITES[suite])
            or tuple(trial["policies"]) != BOTH
            or trial["policies"] != first["policies"]
            or env["dual_tables"] is not dual
            or env.get("fixed_table", False) is not fixed
            or any(env[k] != first["environment"][k] for k in fields)
            or env["model_revision"] != reference["environment"]["model_revision"]
        ):
            raise ValueError("Expected the same three-bit fit, Qwen revision, plans and prompts")
    outputs = {k: {} for k in (*BOTH, "reference")}
    for name in SUITES[suite]:
        group = reference["groups"][name]
        rows = group["rows"]["reference"]
        protocol.validate(group, name, prompts[name], rows)
        outputs["reference"][name] = rows
        for policy in BOTH:
            runs = []
            for trial in trials:
                group = trial["groups"][name]
                rows = group["rows"][policy]
                protocol.validate(group, name, prompts[name], rows)
                runs.append(rows)
            outputs[policy][name] = protocol.average(runs)
    return outputs


def compare(outputs, scores, names, *, timed):
    def marks(key):
        return [scores[key][name] for name in names]

    def rows(key):
        return [outputs[key][name] for name in names]

    result = {}
    for key in BOTH:
        batch = report.flatten(outputs[key], names)
        result[key] = {
            "against_fp16": paired.grade(marks(key), marks("reference")),
            "agreement": paired.exact(batch, report.flatten(outputs["reference"], names)),
        }
        if timed:
            result[key]["timing"] = paired.timing(batch)
    result["change_from_four_bits"] = paired.grade(marks("all"), marks(CONTROL))
    if timed:
        result["relative"] = paired.relative(
            rows("all"),
            rows(CONTROL),
            marks=zip(
                report.flatten(scores["all"], names),
                report.flatten(scores[CONTROL], names),
                strict=True,
            ),
        )
    return result


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    trials = [json.loads(path.read_bytes()) for path in args.runs]
    suite = trials[0]["suite"]
    prompts = cases(args.fork, args.model, remaining=suite == "fresh")
    data = collect(trials, json.loads(args.reference.read_bytes()), prompts)
    scores = report.score(args, data, prompts)
    groups = SUITES[suite]
    timed = [g for g in groups if g != "extra_math"]
    label = "dual-table" if trials[0]["environment"]["dual_tables"] else "fixed-table"
    out = {
        "scope": f"Three-bit {label} MLP versus the four-bit control. "
        "All paired timings include prefill. Extra math contributes only to quality.",
        "suite": suite,
        "trials_sha256": [sha(path) for path in args.runs],
        "reference_sha256": sha(args.reference),
        "timed": compare(data, scores, timed, timed=True),
        "groups": {g: compare(data, scores, [g], timed=g in timed) for g in groups},
    }
    if "extra_math" in groups:
        out["all_math"] = compare(data, scores, ["fresh_math", "extra_math"], timed=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(out["timed"]["relative"]["speedup"], out["timed"]["change_from_four_bits"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fork", type=Path, default=WORK)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli.add_argument("--grader", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("runs", type=Path, nargs="+")
    run(cli.parse_args())

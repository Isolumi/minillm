"""Publish paired measurements without shipping prompts, reference answers or model text."""

import argparse
import json
from pathlib import Path
from statistics import fmean


def export(plan, prompts, outputs, scores):
    """Store columns in request order. Matching answers get the same local integer."""
    candidate = plan["candidate"]
    families = {"reference": "reference", "minillm": candidate, **plan["families"]}
    if len(families) != 2 + len(plan["families"]) or len(set(families.values())) != len(families):
        raise ValueError("Expected unique family and policy names")
    groups = {}
    for key in [*plan["protocol"]["held_out_timing"], "extra_math"]:
        cases = prompts[key]
        ids = [{} for _ in cases]
        by_family = {}
        for family, name in families.items():
            rows, grades = outputs[name][key], scores[name][key]
            answers = []
            for i, (case, row, passed) in enumerate(zip(cases, rows, grades, strict=True)):
                if case["index"] != row["index"] or passed not in (0, 1):
                    raise ValueError("Mismatched request or invalid task grade")
                identity = (tuple(row["output_ids"]), row["terminal_id"])
                answers.append(ids[i].setdefault(identity, len(ids[i])))
            data = by_family[family] = {
                "passed": grades,
                "answer": answers,
                "visible": [len(r["output_ids"]) for r in rows],
                "capped": [int(r["terminal_id"] is None) for r in rows],
            }
            if key in plan["protocol"]["held_out_timing"]:
                data["wall_ms"] = [r["total_ms"] for r in rows]
                if name == candidate:
                    data["first_ms"] = [r["ttft_ms"] for r in rows]
                    data["passes"] = [len(r["block_lengths"]) for r in rows]
        groups[key] = {
            "requests": len(cases),
            "prompt_tokens": [len(c["prompt"]) for c in cases],
            "by_family": by_family,
        }
    return {
        "policies": families,
        "timed": plan["protocol"]["held_out_timing"],
        "units": (
            "Columns share the same prompt order across all engines within each workload. "
            "Answer numbers restart at each prompt. Equal numbers mean identical visible token "
            "IDs and stop. Zero denotes the FP16 reply. Times are launch means in milliseconds "
            "unless aggregation marks a policy as first. "
            "Only the two timed groups contribute to speed. Extra math contributes to grading."
        ),
        "groups": groups,
    }


def compare(samples, instructions=None):
    """Recompute rates for a request mix. Average tokens and times separately before dividing."""
    a, b = (samples["groups"][key] for key in samples["timed"])
    if instructions is None:
        instructions = a["requests"] / (a["requests"] + b["requests"])
    if not 0 <= instructions <= 1:
        raise ValueError("Instruction share must lie between zero and one")
    result = {}
    for family in samples["policies"]:
        left, right = a["by_family"][family], b["by_family"][family]

        def mean(field, x=left, y=right):
            return instructions * fmean(x[field]) + (1 - instructions) * fmean(y[field])

        ms = mean("wall_ms")
        result[family] = {
            "tokens_s": 1000 * mean("visible") / ms,
            "correct_s": 1000 * mean("passed") / ms,
            "mean_ms": ms,
        }
    controls = [k for k in result if k not in ("reference", "minillm")]
    race = {}
    for rate in ("tokens_s", "correct_s"):
        leader = max(controls, key=lambda name: result[name][rate])
        best = result[leader][rate]
        race[rate] = {
            "fastest": leader,
            "ratio": result["minillm"][rate] / best if best else None,
        }
    return {"instruction_fraction": instructions, "comparison": race, "rates": result}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("samples", type=Path)
    cli.add_argument("--instructions", type=float, help="Fraction of requests from IFEval")
    args = cli.parse_args()
    print(json.dumps(compare(json.loads(args.samples.read_bytes()), args.instructions), indent=2))

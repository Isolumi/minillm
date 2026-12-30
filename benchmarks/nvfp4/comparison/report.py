"""Compare local raw trial files and rival result directories, then grade offline."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from benchmarks.forktree.data import WORK, cases, digest, grade
from minillm.tokenizer import DEFAULT_MODEL

from . import paired, samples
from .protocol import collect

TIMED = {
    "primary": ("instructions", "math"),
    "reserve": ("reserve_instructions", "reserve_math"),
    "fresh": ("fresh_instructions", "fresh_math"),
    "short": ("short",),
}
SEEN = (
    "instructions",
    "format",
    "reserve_instructions",
    "math",
    "math64",
    "reserve_math",
    "short",
)
FRESH = ("fresh_instructions", "fresh_math", "extra_math")
TASKS = {
    "primary_strict": ("instructions",),
    "primary_math": ("math",),
    "reserve_strict": ("reserve_instructions",),
    "reserve_math": ("reserve_math",),
    "initial_strict": ("instructions", "format", "reserve_instructions"),
    "initial_math": ("math", "math64", "reserve_math"),
    "fresh_strict": ("fresh_instructions",),
    "fresh_math": ("fresh_math", "extra_math"),
    "all_strict": (
        "instructions",
        "format",
        "reserve_instructions",
        "fresh_instructions",
    ),
    "all_math": ("math", "math64", "reserve_math", "fresh_math", "extra_math"),
}


def score(args, results, prompts):
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    strict = {}
    values = {name: defaultdict(list) for name in results}
    for name, groups in results.items():
        for group, rows in groups.items():
            if group == "short":
                continue
            for case, row in zip(prompts[group], rows, strict=True):
                text = tokenizer.decode(row["output_ids"])
                if "math" in group:
                    values[name][group].append(int(grade(case, text)))
                else:
                    strict.setdefault((name, group), []).append((row["index"], text))
    if strict:
        # No model access in the checker and no checker imports in the runtime.
        lines = "".join(json.dumps(item) + "\n" for batch in strict.values() for item in batch)
        process = subprocess.run(
            [
                args.grader,
                Path(__file__).with_name("strict.py"),
                args.fork / "ifeval/ifeval_input_data.jsonl",
            ],
            input=lines,
            capture_output=True,
            check=False,
            text=True,
        )
        if process.returncode:
            raise RuntimeError(process.stderr)
        marks = list(map(int, process.stdout.splitlines()))
        if len(marks) != sum(map(len, strict.values())) or set(marks) - {0, 1}:
            raise ValueError("Unexpected IFEval checker output")
        it = iter(marks)
        for (name, group), batch in strict.items():
            values[name][group] = [next(it) for _ in batch]
    return values


def flatten(data, groups):
    return [r for g in groups for r in data[g]]


def fresh_panel(plan, local, baseline, outputs, scores, prompts):
    """Compare the fixed entrants and reselect the winner within each paired draw."""
    controls = list(plan["families"].values())
    if (
        local != plan["candidate"]
        or baseline != plan["competitor"]
        or baseline not in controls
        or len({local, *controls}) != len(controls) + 1
        or not {local, *controls}.issubset(outputs)
    ):
        raise ValueError("The comparison requires all frozen entrants")
    groups = TIMED["fresh"]
    for key in FRESH if "extra_math" in plan["protocol"]["inputs"] else groups:
        expected = plan["protocol"]["inputs"][key]
        if len(prompts[key]) != expected["count"] or digest(prompts[key]) != expected["sha256"]:
            raise ValueError(f"Changed frozen prompts in {key}")
        if any(key not in outputs[name] or key not in scores[name] for name in [local, *controls]):
            raise ValueError(f"Incomplete frozen comparison for {key}")
    summary = {
        "families": plan["families"],
        "candidate": local,
        "preselected": baseline,
    }
    for label in ("fresh", *groups):
        keys = groups if label == "fresh" else (label,)
        own = [outputs[local][key] for key in keys]
        entrants = {name: [outputs[name][key] for key in keys] for name in controls}
        race = paired.fastest(own, entrants)

        def graded(name, keys=keys):
            return [
                [
                    dict(row, passed=mark)
                    for row, mark in zip(outputs[name][key], scores[name][key], strict=True)
                ]
                for key in keys
            ]

        # A different engine may deliver the most correct answers per second.
        # Charge the time of every failed or capped answer to its own engine.
        race["fastest_correct"] = paired.fastest(
            graded(local), {name: graded(name) for name in controls}, measure="correct"
        )
        race["paired"] = {
            name: paired.relative(
                own,
                rows,
                marks=zip(
                    flatten(scores[local], keys),
                    flatten(scores[name], keys),
                    strict=True,
                ),
            )
            for name, rows in entrants.items()
        }
        summary[label] = race
    return summary


def launch_rates(files, plan, groups):
    """Check launch variability separately from resampling the prompt distribution."""
    n = plan["protocol"]["independent_launches_per_engine"]
    candidate = plan["candidate"]
    controls = list(plan["families"].values())
    rates = {}
    for policy in (candidate, *controls):
        runs = [[f["timings"][g] for f in files[policy] if g in f["timings"]] for g in groups]
        if not runs or any(len(rows) != n for rows in runs):
            raise ValueError("Expected one timing per group in each launch")
        rates[policy] = [
            1000 * sum(r["visible_tokens"] for r in batch) / sum(r["wall_ms"] for r in batch)
            for batch in zip(*runs, strict=True)
        ]
    fastest = [max(rates[key][i] for key in controls) for i in range(n)]
    return {
        "tokens_s_in_input_order": rates,
        "speedup_by_launch": [a / b for a, b in zip(rates[candidate], fastest, strict=True)],
        "slowest_candidate_over_fastest_control": min(rates[candidate]) / max(fastest),
    }


def sensitivity(args, plan, repeats, outputs, scores, prompts):
    """Substitute all changed engines' second runs and keep the other estimates fixed."""
    alternative = {k: v["second"] for k, v in repeats.items() if v["second"] is not None}
    result = {
        "by_engine": {
            k: {"aggregation": v["aggregation"], "groups": v["groups"]} for k, v in repeats.items()
        },
    }
    if not alternative:
        return result
    second = score(args, alternative, prompts)
    result["second_panel"] = fresh_panel(
        plan, plan["candidate"], args.against, outputs | alternative, scores | second, prompts
    )
    result["second_quality"] = {
        name: {
            "fresh_strict": paired.grade(
                [second[name]["fresh_instructions"]], [scores["reference"]["fresh_instructions"]]
            ),
            "fresh_math": paired.grade(
                [second[name][g] for g in TASKS["fresh_math"]],
                [scores["reference"][g] for g in TASKS["fresh_math"]],
            ),
            "fresh_exact": paired.exact(flatten(rows, FRESH), flatten(outputs["reference"], FRESH)),
        }
        for name, rows in alternative.items()
    }
    return result


def screening_sensitivity(args, screening, outputs, scores, prompts):
    """Report full second screening launches separately when greedy results changed."""
    groups = TIMED["primary"]
    result = {
        name: {"aggregation": record["aggregation"], "groups": record["groups"]}
        for name, record in screening.items()
    }
    changed = {name: r["second"] for name, r in screening.items() if r["second"] is not None}
    if changed:
        marks = score(args, changed, prompts)
        for name, runs in changed.items():
            rows = flatten(runs, groups)
            result[name]["second"] = {
                "timing": paired.timing(rows),
                "vs_reference": {
                    g: paired.grade([marks[name][g]], [scores["reference"][g]]) for g in groups
                },
                "vs_first": {g: paired.grade([marks[name][g]], [scores[name][g]]) for g in groups},
                "exact": paired.exact(rows, flatten(outputs["reference"], groups)),
            }
    return result


def report(args):
    prompts = cases(args.fork, args.model, remaining=True)
    plan = json.loads(args.panel.read_bytes()) if args.panel else None
    destination = getattr(args, "samples", None)
    if destination and (not plan or destination.exists() or destination == args.out):
        raise ValueError("Use --panel and a new, separate path for --samples")
    outputs, files, repeats = {}, {}, {}
    screening = (
        {}
        if plan and plan["protocol"].get("initial_disagreement") == "first_complete_launch"
        else None
    )
    for name, *sources in args.data:
        if not sources or name in outputs:
            raise ValueError("Each --data requires one unique policy name followed by its files")
        outputs[name], files[name] = collect(
            name, sources, prompts, plan=plan, repeats=repeats, screening=screening
        )
    ref, baseline = outputs["reference"], outputs[args.against]
    scores = score(args, outputs, prompts)

    def relative(name, groups):
        marks = None
        if all(g in scores[name] and g in scores[args.against] for g in groups):
            marks = zip(
                flatten(scores[name], groups),
                flatten(scores[args.against], groups),
                strict=True,
            )
        return paired.relative(
            [outputs[name][g] for g in groups],
            [baseline[g] for g in groups],
            marks=marks,
        )

    result = {"against": args.against, "sources": files, "timing": {}, "quality": {}}
    if screening:
        result["screening_repeats"] = screening_sensitivity(
            args, screening, outputs, scores, prompts
        )
    if plan:
        result["fresh_panel"] = fresh_panel(
            plan, plan["candidate"], args.against, outputs, scores, prompts
        )
        result["fresh_panel"]["launch_rates"] = launch_rates(files, plan, TIMED["fresh"])
        if repeats:
            result["fresh_panel"]["repeatability"] = sensitivity(
                args, plan, repeats, outputs, scores, prompts
            )
    if args.race:
        local, *controls = args.race
        if (
            not controls
            or len(set(args.race)) != len(args.race)
            or args.against not in controls
            or not set(args.race).issubset(outputs)
        ):
            raise ValueError("Specify distinct policies including the selected baseline")
        # Evaluate only the common selection set. Freeze its winning
        # configuration before running any held-out comparison.
        result["selection"] = {"candidate": local}
        for label in ("primary", *TIMED["primary"]):
            keys = TIMED["primary"] if label == "primary" else (label,)
            result["selection"][label] = paired.fastest(
                [outputs[local][k] for k in keys],
                {name: [outputs[name][k] for k in keys] for name in controls},
            )
    # Per-request rates answer a different question from total tokens/s.
    # Choose one winner for each fixed length cohort, including the empty
    # responses in the aggregate time.
    panels = {}
    if args.race:
        panels["primary"] = (args.race[0], args.race[1:])
    if plan:
        panels["fresh"] = (plan["candidate"], plan["families"].values())
    if panels:
        result["request_costs"] = {
            key: paired.request_costs(
                flatten(ref, TIMED[key]),
                flatten(outputs[ours], TIMED[key]),
                {name: flatten(outputs[name], TIMED[key]) for name in competitors},
            )
            for key, (ours, competitors) in panels.items()
        }
    for label, groups in TIMED.items():
        if not all(g in baseline for g in groups):
            continue
        goal = 2 * paired.timing(flatten(baseline, groups))["tokens_s"]
        table = result["timing"][label] = {}
        for name, batch in outputs.items():
            if not all(g in batch for g in groups):
                continue
            rows = flatten(batch, groups)
            entry = table[name] = paired.timing(rows)
            if budget := paired.decode_budget(rows, goal):
                entry["decode"] = budget
            if len(groups) > 1:
                entry["groups"] = {g: paired.timing(batch[g]) for g in groups}
                for g in groups:
                    subgroup_goal = 2 * paired.timing(baseline[g])["tokens_s"]
                    if budget := paired.decode_budget(batch[g], subgroup_goal):
                        entry["groups"][g]["decode"] = budget
                    if name != args.against:
                        entry["groups"][g]["relative"] = relative(name, (g,))
            if name != args.against:
                entry["relative"] = relative(name, groups)
            print(label, name, round(entry["tokens_s"], 2))
    for name, groups in outputs.items():
        section = result["quality"][name] = {}
        for label, keys in TASKS.items():
            if all(g in scores[name] and g in scores["reference"] for g in keys):
                section[label] = paired.grade(
                    [scores[name][g] for g in keys],
                    [scores["reference"][g] for g in keys],
                )
        for label, keys in {
            "primary": TIMED["primary"],
            "reserve": TIMED["reserve"],
            "short": TIMED["short"],
            "initial": SEEN,
            "fresh_timed": TIMED["fresh"],
            "fresh": FRESH,
            "all": SEEN + FRESH,
        }.items():
            if all(g in groups and g in ref for g in keys):
                section[label + "_exact"] = paired.exact(flatten(groups, keys), flatten(ref, keys))
    if destination:
        columns = samples.export(plan, prompts, outputs, scores)
        if repeats:
            columns["aggregation"] = {name: row["aggregation"] for name, row in repeats.items()}
        with destination.open("x") as f:
            json.dump(columns, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli.add_argument("--fork", type=Path, default=WORK)
    cli.add_argument(
        "--grader",
        type=Path,
        required=True,
        help="Python with Google's instruction_following_eval",
    )
    cli.add_argument("--against", required=True)
    cli.add_argument(
        "--panel",
        type=Path,
        help="Frozen family finalists and prompt digests for the fresh comparison",
    )
    cli.add_argument("--race", nargs="+", help="Candidate followed by all primary competitors")
    cli.add_argument("--samples", type=Path, help="Export paired measurements for --panel")
    cli.add_argument(
        "--data",
        action="append",
        nargs="+",
        required=True,
        help="Policy followed by raw paths",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.write_text(json.dumps(report(args), indent=2, allow_nan=False) + "\n")

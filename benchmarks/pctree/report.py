"""Validate archived DFlash paths, score replies, and pair only co-timed policies."""

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.forktree.data import WORK as FORK_WORK
from benchmarks.forktree.report import compare, signature, summarize
from minillm.tokenizer import DEFAULT_MODEL

from .benchmark import SETTINGS
from .markov import DEPTH, WIDTH
from .prepare import MODEL, REVISION

CONTROL = "hybrid"
GROUPS = {
    "mixed": ("instructions", "math"),
    "reserve": ("reserve_instructions", "reserve_math"),
    "development": ("dev_instructions", "dev_math"),
    "instructions": ("instructions",),
    "math": ("math",),
}


def validate(runs, control):
    """Reject any change to the archived outputs, pass boundaries or copy decisions."""
    matched = {}
    for run in runs:
        if tuple(run["policies"]) == ("reference",):
            continue
        for name, batch in run["groups"].items():
            if set(batch["rows"]) != set(run["policies"]) or CONTROL not in batch["rows"]:
                raise ValueError("Run every timed policy alongside hybrid")
            rows = batch["rows"][CONTROL]
            if name in control:
                archive = control[name]
                if archive["input_sha"] != batch["input_sha"] or archive[
                    "reply_and_path_sha"
                ] != signature(rows):
                    raise ValueError(f"DFlash control changed on {name}")
                matched[name] = len(rows)
            for policy, other in batch["rows"].items():
                for base, r in zip(rows, other, strict=True):
                    if any(r[k] != base[k] for k in ("index", "output_ids", "terminal_id")):
                        raise ValueError(f"Changed output in {name}, {policy}, {base['index']}")
                    decisions = len(r["output_ids"]) + (r["terminal_id"] is not None) - 1
                    if sum(r["block_lengths"]) != decisions:
                        raise ValueError("Pass lengths disagree with output length")
                    if len(r["block_lengths"]) != len(r["lookup_rounds"]):
                        raise ValueError("Missing copy flags")
                    for n, copy in zip(r["block_lengths"], r["lookup_rounds"], strict=True):
                        if not 1 <= n <= (WIDTH if copy else DEPTH + 1):
                            raise ValueError("Impossible accepted path length")
    return matched


def drafts(groups):
    accepted = passes = 0
    for rows in groups.values():
        for r in rows[0]:
            for n, copy in zip(r["block_lengths"], r["lookup_rounds"], strict=True):
                if not copy:
                    passes += 1
                    accepted += n - 1
    return accepted / passes if passes else None


def request_outcomes(runs, groups, policy):
    """Count a repeated request once. Verified paths are identical across timing runs."""
    counts = Counter()
    for g in groups:
        first = next(r for r in runs if g in r["groups"] and policy in r["policies"])
        rows = first["groups"][g]["rows"]
        for x, y in zip(rows[CONTROL], rows[policy], strict=True):
            delta = len(y["block_lengths"]) - len(x["block_lengths"])
            counts["fewer" if delta < 0 else "more" if delta > 0 else "same"] += 1
    return {k: counts[k] for k in ("fewer", "same", "more")}


def aligned(runs, groups, baseline, policy):
    """For a one-off ablation, use the control in the same launch."""
    pairs = [
        r
        for r in runs
        if all(g in r["groups"] for g in groups)
        and policy in r["policies"]
        and baseline in r["policies"]
    ]
    if not pairs:
        return None

    def records(name):
        return {g: [r["groups"][g]["rows"][name] for r in pairs] for g in groups}

    # Reuse the DFlash paired bootstrap, which compares against the hybrid key.
    result = summarize({CONTROL: records(baseline), "candidate": records(policy)}, groups)
    x = result["candidate"]
    return {
        "mean": x["mean"],
        "launches": x["launches"],
        "drafts_per_noncopy_pass": drafts(records(policy)),
        "baseline": result[CONTROL]["mean"],
        **x["vs"][CONTROL],
    }


def report(files, work, model):
    archive = json.loads(Path(__file__).with_name("control.json").read_bytes())
    runs = [json.loads(path.read_bytes()) for path in files]
    timed = [r for r in runs if "reference" not in r["policies"]]
    if not timed or any(r["environment"] != timed[0]["environment"] for r in timed):
        raise ValueError("Expected one environment and source revision for all timed launches")
    for r in timed:
        if any(SETTINGS[name] != cfg for name, cfg in r["policies"].items()):
            raise ValueError("Run configuration differs from the benchmark")
    matches = validate(runs, archive["groups"])
    # Validate pinned datasets, order, policy configs, stops and repeatability,
    # then score the mechanical checks separately from token agreement.
    result = compare(files, work, model)
    timing = {}
    for key, variants in result["timing"].items():
        if CONTROL not in variants:
            continue
        groups = GROUPS[key]
        timing[key] = {}
        for name, info in variants.items():
            if name == "reference":
                continue
            item = {k: info[k] for k in ("mean", "launches")}
            all_rows = {
                g: [
                    r["groups"][g]["rows"][name]
                    for r in runs
                    if name in r["policies"] and g in r["groups"]
                ]
                for g in groups
            }
            item["drafts_per_noncopy_pass"] = drafts(all_rows)
            if name != CONTROL:
                item["requests_by_pass_count_vs_hybrid"] = request_outcomes(runs, groups, name)
                if len(info["launches"]) == len(variants[CONTROL]["launches"]):
                    item["vs_hybrid"] = info["vs"][CONTROL]
                else:
                    matched = aligned(runs, groups, CONTROL, name)
                    item["vs_hybrid"] = {
                        k: matched[k] for k in ("change_pct", "paired_95", "baseline")
                    }
            timing[key][name] = item
    comparisons = {}
    for before, after in [
        ("shared", "pctree"),
        ("pctree", "parallel"),
        ("parallel", "compact"),
        ("wide", "compact"),
    ]:
        match = aligned(runs, GROUPS["mixed"], before, after)
        if match:
            comparisons[f"{after}_vs_{before}"] = match
    metadata = result["runs"]
    environments = []
    for row in metadata:
        env = row.pop("environment")
        if env not in environments:
            environments.append(env)
        row["env"] = environments.index(env)
        row["policies"] = list(row["policies"])
    return {
        "baseline_revision": archive["base_revision"],
        "drafter": {"model": MODEL, "revision": REVISION},
        "batch_size": 1,
        "target_temperature": 0,
        "enable_thinking": False,
        "verification_slots": WIDTH,
        "inputs": result["inputs"],
        "archived_hybrid_matches": matches,
        "environments": environments,
        "policies": {k: v for r in runs for k, v in r["policies"].items()},
        "runs": metadata,
        "timing": timing,
        "comparisons": comparisons,
        "quality": {
            name: {
                "scores": x["scores"],
                "against": {k: v for k, v in x["against"].items() if k in (CONTROL, "reference")},
            }
            for name, x in result["quality"].items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--fork", type=Path, default=FORK_WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    output = report(args.files, args.fork, args.model)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for g, batch in output["timing"].items():
        for k, v in batch.items():
            t = v["mean"]
            print(g, k, t["draft_tokens_per_pass"], t["pass_ms"], t["tokens_s"])

"""Score after timing. Pair identical inputs, count visible tokens and compare whole replies."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from minillm.tokenizer import DEFAULT_MODEL

from .data import WORK, cases, digest, grade

METRICS = 9


def signature(rows):
    # This also checks stopping decisions and exact pass boundaries. Timing varies.
    keys = ("index", "output_ids", "terminal_id", "block_lengths", "lookup_rounds")
    seq = [[r[k] for k in keys] for r in rows]
    return hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()


def measures(r):
    out = len(r["output_ids"])
    steps = r.get("block_lengths", [])
    decisions = sum(steps)
    if steps:
        assert decisions + 1 == out + (r["terminal_id"] is not None)
    return (
        out,
        r["total_ms"],
        decisions,
        len(steps),
        r["total_ms"] - r.get("ttft_ms", 0),
        sum(k > 1 for k in steps),
        sum(r.get("lookup_rounds", [])),
        sum(k > 4 for k in steps),
        sum(k > 8 for k in steps),
    )


def rates(total):
    visible, ms, decisions, rounds, decode, accepted, copies, four, eight = map(float, total)
    result = {"visible_tokens": int(visible), "seconds": ms / 1000, "tokens_s": visible * 1000 / ms}
    if rounds:
        result.update(
            passes=int(rounds),
            decisions=int(decisions),
            accepted_draft_tokens=int(decisions - rounds),
            pass_ms=decode / rounds,
            decisions_per_pass=decisions / rounds,
            draft_tokens_per_pass=(decisions - rounds) / rounds,
            advances_pct=100 * accepted / rounds,
            accepted_4plus_pct=100 * four / rounds,
            accepted_8plus_pct=100 * eight / rounds,
            copy_passes=int(copies),
        )
    return result


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def paired(a, b):
    """Resample complete prompt pairs within each cohort, pooling timing repeats."""
    rng = np.random.default_rng(5090)
    total = np.zeros((10000, 2, METRICS))
    for name, rows in a.items():
        assert list(rows) == list(b[name])
        mat = np.asarray([(rows[k], b[name][k]) for k in rows])
        for j in range(0, len(total), 500):
            indices = rng.integers(len(rows), size=(500, len(rows)))
            total[j : j + 500] += mat[indices].sum(axis=1)
    orig, new = total.transpose(1, 2, 0)

    def relative(after, before):
        return interval(100 * (after / before - 1))

    bounds = {
        "tokens_s_change_pct": relative(new[0] / new[1], orig[0] / orig[1]),
        "decisions_per_pass_change_pct": relative(new[2] / new[3], orig[2] / orig[3]),
        "pass_time_delta_ms": interval(new[4] / new[3] - orig[4] / orig[3]),
    }
    if np.all(orig[2] > orig[3]):
        bounds["draft_tokens_per_pass_change_pct"] = relative(
            new[2] / new[3] - 1, orig[2] / orig[3] - 1
        )
    return bounds


def summarize(records, groups):
    # Every launch must contain the full group and replay the same verified paths.
    result = {}
    for name, batches in records.items():
        if not all(key in batches for key in groups):
            continue
        counts = {len(batches[k]) for k in groups}
        if len(counts) != 1:
            raise ValueError("Unbalanced timing repeats")
        agg = defaultdict(dict)
        per_launch = []
        for idx in range(counts.pop()):
            total = np.zeros(METRICS)
            for g in groups:
                for r in batches[g][idx]:
                    vec = np.asarray(measures(r))
                    total += vec
                    agg[g].setdefault(r["index"], np.zeros(METRICS))
                    agg[g][r["index"]] += vec
            per_launch.append(rates(total))
        pooled = rates(sum(sum(x.values()) for x in agg.values()) / len(per_launch))
        result[name] = {"mean": pooled, "launches": per_launch, "pairs": agg}
    for name, x in result.items():
        if "pass_ms" not in x["mean"]:
            continue
        x["vs"] = {}
        for key in ("original", "ordered", "tail", "fork", "local", "adaptive", "hybrid"):
            if key == name:
                break
            if key not in result:
                continue
            y = result[key]
            change = {
                field: 100 * (x["mean"][field] / y["mean"][field] - 1) if y["mean"][field] else None
                for field in ("tokens_s", "decisions_per_pass", "draft_tokens_per_pass", "pass_ms")
            }
            x["vs"][key] = {"change_pct": change, "paired_95": paired(y["pairs"], x["pairs"])}
    for x in result.values():
        del x["pairs"]
    return result


def compare(files, work, model):
    prepared = cases(work, model, remaining=True)
    controls = json.loads(Path(__file__).with_name("control.json").read_bytes())["groups"]
    reproduced = {}
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    records = defaultdict(lambda: defaultdict(list))
    metadata = []
    inputs = {}
    settings = {}
    seen = set()
    for path in files:
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen:
            raise ValueError(f"Duplicate launch in {path}")
        seen.add(sha)
        raw = json.loads(data)
        for k, config in raw["policies"].items():
            if settings.setdefault(k, config) != config:
                raise ValueError(f"Cannot combine different configurations of {k}")
        metadata.append(
            {
                "file": path.name,
                "sha256": sha,
                "policies": raw["policies"],
                "environment": raw["environment"],
                "offset": raw["offset"],
            }
        )
        for g, batch in raw["groups"].items():
            if batch["input_sha"] != digest(prepared[g]) or batch["limit"] != (
                128 if g == "short" else 512
            ):
                raise ValueError(f"Unmatched inputs in {path}")
            inputs[g] = {
                "sha256": batch["input_sha"],
                "requests": len(prepared[g]),
                "limit": batch["limit"],
            }
            for name, rows in batch["rows"].items():
                previous = records[name][g]
                if [r["index"] for r in rows] != [c["index"] for c in prepared[g]]:
                    raise ValueError("Input order or size changed")
                if name == "original" and g in controls:
                    control = controls[g]
                    if (
                        batch["input_sha"] != control["input_sha"]
                        or signature(rows) != control["reply_and_path_sha"]
                    ):
                        raise ValueError(f"The archived control changed on {g}")
                    reproduced[g] = len(rows)
                if previous:
                    for r, p in zip(rows, previous[0], strict=True):
                        for k in ("output_ids", "terminal_id", "block_lengths", "lookup_rounds"):
                            if r.get(k) != p.get(k):
                                raise ValueError(f"Unstable {name}, {g}, {r['index']}, {k}")
                previous.append(rows)
    quality = {}
    for name, groups in records.items():
        checks = {}
        visible = {}
        for g, launches in groups.items():
            for row, case in zip(launches[0], prepared[g], strict=True):
                key = (g, case["index"])
                ids = row["output_ids"]
                visible[key] = (ids, row["terminal_id"])
                passed = grade(case, tokenizer.decode(ids))
                if passed is not None:
                    task = "math" if g in ("math64", "math") else g
                    checks.setdefault(task, {})[key] = passed
        quality[name] = (visible, checks)
    scores = {}
    for name, (ids, checks) in quality.items():
        result = {
            "scores": {g: [sum(v.values()), len(v)] for g, v in checks.items()},
            "against": {},
        }
        for base, (refs, correct) in quality.items():
            if base == name:
                continue
            shared = ids.keys() & refs.keys()
            out = {
                "exact": [sum(ids[k][0] == refs[k][0] for k in shared), len(shared)],
                "exact_with_stop": [sum(ids[k] == refs[k] for k in shared), len(shared)],
            }
            for kind, task in checks.items():
                if kind not in correct:
                    continue
                overlap = task.keys() & correct[kind].keys()
                win = sum(task[k] and not correct[kind][k] for k in overlap)
                loss = sum(not task[k] and correct[kind][k] for k in overlap)
                out[kind] = {"gains": win, "losses": loss, "pairs": len(overlap)}
            result["against"][base] = out
        scores[name] = result
    timing = {}
    for key, groups in {
        "mixed": ["instructions", "math"],
        "reserve": ["reserve_instructions", "reserve_math"],
        "fresh": ["fresh_instructions", "fresh_math"],
        "development": ["dev_instructions", "dev_math"],
        "instructions": ["instructions"],
        "math": ["math"],
    }.items():
        report = summarize(records, groups)
        if report:
            timing[key] = report
    return {
        "inputs": inputs,
        "runs": metadata,
        "archived_control_matches": reproduced,
        "quality": scores,
        "timing": timing,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = compare(args.files, args.work, args.model)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for group, items in result["timing"].items():
        for policy, info in items.items():
            print(group, policy, info["mean"])

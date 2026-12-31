"""Combine the untimed WikiText audit and the separately frozen generation samples."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.nvfp4.comparison.paired import grade

from .common import (
    FIELDS,
    IDS_SHA,
    LENGTH,
    LOCK,
    LOCK_SHA,
    ROWS,
    START,
    WINDOWS,
    lock,
    nvidia_shards,
    sha,
    validate_row,
)

HERE = Path(__file__).resolve().parent
EVIDENCE = LOCK.parent / "evidence"
OURS = ("minillm", "dual3", "fixed3")
DENSE_CHECK = {"minillm", "dual3", "fixed3", "tqllm"}
TRACE = {"vllm", "sglang", "tensorrt_llm", "exllamav3"}
N = WINDOWS * ROWS
REPS = 10000
SEED = 5090


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as file:
        json.dump(data, file, allow_nan=False, indent=2)
        file.write("\n")


def mode(family):
    if family in DENSE_CHECK:
        return "runtime_choices_dense_readout"
    return "runtime_trace" if family in TRACE else "runtime_verifier"


def dropped_labels(name):
    return (
        "labels_strictly_below_cutoff"
        if name == "tqllm"
        else "labels_outside_shortlist"
    )


def distribution_source(family):
    """The top-1 choices always come from the benchmarked target."""
    if family in OURS:
        return "diagnostic_full_fp16_head"
    if family == "tqllm":
        return "diagnostic_full_int8_mode"
    if family == "reference":
        return "fp16_reference"
    return mode(family)


def verify_edge_profiles(evidence, width):
    """Keep the fresh-prefill failures visible alongside the same-profile checks."""
    reported = evidence["scoring_vs_fresh_prefill"]
    windows = [WINDOWS] * 4
    if (
        evidence["width"] != width
        or evidence["kv"] != "fp8"
        or evidence["windows"] != WINDOWS
        or evidence["prefix_lengths"]
        != [START - 1, START, START + width - 1, LENGTH - 1]
        or evidence["prefill_at_maximum"] != windows
        or evidence["verify_root_at_maximum"] != windows
        or not evidence["changed_suffix_preserves_prefix"]
        or len(reported) != 4
        or reported[0] != WINDOWS
        or any(not 0 <= n <= WINDOWS for n in reported)
        or (min(reported[1:]) >= 0.90 * WINDOWS)
        != evidence["original_90pct_cross_profile_check_passed"]
    ):
        raise ValueError("Unexpected Edge-LLM execution profiles")
    for step in ("prefill", "verify_root", "path"):
        total = evidence["path_decisions"] if step == "path" else windows
        for same, best, count in zip(
            evidence[step + "_matches"],
            evidence[step + "_at_maximum"],
            total,
            strict=True,
        ):
            if not 0 <= same <= best <= count <= WINDOWS * 7:
                raise ValueError("Invalid Edge-LLM profile counts")


def verify_evidence(name, evidence, study):
    """Check the published target identities against the frozen settings."""
    if name in OURS:
        if (
            evidence["calibration"] != study["fingerprints"]["calibration_sha"]
            or evidence["shortlist_width"] != 256
            or evidence["width"] != 32
        ):
            raise ValueError(f"Changed verifier or shortlist for {name}")
        fit = {"dual3": "secondary_mlp", "fixed3": "secondary_fixed_mlp"}.get(name)
        expected = study["protocol"][fit]["calibration_sha256"] if fit else None
        if evidence.get("three_fit") != expected:
            raise ValueError(f"Wrong three-bit fit for {name}")
        return
    cfg = study["family_settings"][name]["configuration"]
    if name in {"vllm", "sglang", "tensorrt_llm", "tensorrt_edge", "torch_compile"}:
        hashes = evidence["weights"]
        if [hashes[k] for k in sorted(hashes)] != nvidia_shards(name):
            raise ValueError(f"Unexpected weight shards for {name}")
        if (
            name == "sglang"
            and evidence["packed_scorer"] != cfg["adapted_scorer_sha256"]
        ):
            raise ValueError("Different Arbora packed scorer")
        if name == "tensorrt_edge":
            verify_edge_profiles(evidence, cfg["verify_tokens"])
        if name == "torch_compile" and (
            evidence["head"] != cfg["head"] or evidence["topk"] != cfg["topk"]
        ):
            raise ValueError("Different compiled output head or draft settings")
    elif name in {"llama_cpp", "tqllm"}:
        if name == "tqllm":
            changes = evidence["screen_top1_differs_from_selected"]
            valid = (
                cfg["target_sha256"] == evidence["target_sha256"]
                and evidence["shortlist_width"] == 16
                and len(changes) == WINDOWS
                and all(type(n) is int and 0 <= n <= ROWS for n in changes)
            )
        else:
            sums = LOCK.parent / "comparison" / "llama.sha256"
            valid = (
                evidence["target_sha256"] + "  " + cfg["target"]
                in sums.read_text().splitlines()
            )
        if (
            not valid
            or evidence["library"]
            != study["family_settings"][name]["runtime"]["packages"]
        ):
            raise ValueError(f"Changed GGUF or library for {name}")
    elif name == "exllamav3":
        from benchmarks.nvfp4.comparison.exl import REVISIONS

        revision, _, weights = REVISIONS[cfg["bits"]]
        if revision != cfg["checkpoint_revision"] or weights != evidence["weights"]:
            raise ValueError("Wrong EXL3 checkpoint")
    else:
        raise ValueError("Unknown family")


def pack(work):
    """Drop all prompts and predictions. Entries are sufficient to recompute every interval."""
    teacher = work / "teacher.json"
    frozen = lock()
    reference = read(teacher)
    if reference["lock"] != LOCK_SHA or reference["ids"] != IDS_SHA:
        raise ValueError("Mismatched input or reference")
    data = {"teacher": reference, "teacher_sha256": sha(teacher), "families": {}}
    for family in (*OURS, *frozen["families"]):
        path = work / (family + ".json")
        part = read(path)
        if (
            part["family"] != family
            or part["reference"] != sha(teacher)
            or part["mode"] != mode(family)
            or part["ids"] != IDS_SHA
            or part["lock"] != LOCK_SHA
        ):
            raise ValueError(f"Inconsistent provenance for {family}")
        rows = part["windows"]
        for row in rows:
            validate_row(row)
        data["families"][family] = {
            "mode": part["mode"],
            "evidence": part["evidence"],
            "columns": {key: [row[key] for row in rows] for key in FIELDS},
        }
    return data


def validate(data):
    teacher = data["teacher"]
    if (
        data["teacher_sha256"]
        != hashlib.sha256((json.dumps(teacher, indent=2) + "\n").encode()).hexdigest()
    ):
        raise ValueError("FP16 manifest changed")
    if teacher["lock"] != LOCK_SHA or teacher["ids"] != IDS_SHA:
        raise ValueError("Different model lock or token IDs")
    entries = data["families"]
    study = lock()
    if set(entries) != set(OURS) | set(study["families"]):
        raise ValueError("Incomplete family panel")
    ref = entries["minillm"]["columns"]
    teacher_sha = entries["minillm"]["evidence"]["top1_sha256"]["fp16"]
    for name, item in entries.items():
        cols = item["columns"]
        verify_evidence(name, item["evidence"], study)
        if item["mode"] != mode(name) or not item["evidence"].get(
            "trace", item["evidence"].get("head")
        ):
            raise ValueError("Incorrect score provenance")
        if set(cols) != set(FIELDS) or any(len(x) != WINDOWS for x in cols.values()):
            raise ValueError(f"Incorrect number of windows or metrics for {name}")
        for i in range(WINDOWS):
            validate_row({k: v[i] for k, v in cols.items()})
        if (
            not np.allclose(cols["fp16_nll"], ref["fp16_nll"], rtol=1e-6, atol=1.0e-6)
            or cols["fp16_correct"] != ref["fp16_correct"]
        ):
            raise ValueError(f"{name} used a different teacher")
        if name not in DENSE_CHECK and any(cols["selected_differs"]):
            raise ValueError(f"Wrong runtime top-1 for {name}")
        digests = item["evidence"]["top1_sha256"]
        if digests["fp16"] != teacher_sha or (
            digests["dense"] == digests["selected"]
        ) == any(cols["selected_differs"]):
            raise ValueError("Prediction hashes disagree with the measured counts")
        if name in DENSE_CHECK:
            misses = item["evidence"][dropped_labels(name)]
            if len(misses) != WINDOWS or any(
                not 0 <= n <= ROWS - c
                for n, c in zip(misses, cols["selected_correct"], strict=True)
            ):
                raise ValueError("Invalid shortlist coverage counts")
    total = sum(ref["fp16_correct"])
    ppl = math.exp(math.fsum(ref["fp16_nll"]) / WINDOWS)
    if total != teacher["fp16_correct"] or not math.isclose(
        ppl, teacher["fp16_perplexity"], rel_tol=2.0e-7
    ):
        raise ValueError("Incorrect FP16 reference")


def resamples(n, rng=None):
    """Resample complete windows with replacement. Reuse draws across all models."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    counts = np.ones((REPS + 1, n), dtype=np.float64)
    for first in range(1, REPS + 1, 500):
        indices = rng.integers(n, size=(500, n))
        flat = indices + n * np.arange(500)[:, None]
        counts[first : first + 500] = np.bincount(
            flat.ravel(), minlength=500 * n
        ).reshape(500, n)
    return counts / n


def estimate(x):
    return {
        "value": float(x[0]),
        "paired_window_95": np.quantile(x[1:], [0.025, 0.975]).tolist(),
    }


def vector(cols, weights, teacher=False):
    def rate(name):
        return weights @ np.array(cols[name]) * (100 / ROWS)

    if teacher:
        constant = np.full(len(weights), 100.0)
        return {
            "nll": weights @ cols["fp16_nll"],
            "kl": np.zeros(len(weights)),
            "accuracy": rate("fp16_correct"),
            "agreement": constant,
        }
    return {
        "nll": weights @ cols["nll"],
        "kl": weights @ cols["kl_from_fp16"],
        "accuracy": rate("selected_correct"),
        "agreement": rate("selected_matches"),
    }


def paired(a, b):
    """Positive accuracy/agreement deltas favor a. Negative distribution deltas favor a."""
    change = a["nll"] - b["nll"]
    return {
        "ppl_change_pct": estimate(np.expm1(change) * 100),
        "nll_delta": estimate(change),
        "kl_delta": estimate(a["kl"] - b["kl"]),
        "accuracy_delta_pp": estimate(a["accuracy"] - b["accuracy"]),
        "agreement_delta_pp": estimate(a["agreement"] - b["agreement"]),
    }


def quality(data, original):
    validate(data)
    if (
        data["teacher"]["original"]
        != hashlib.sha256((json.dumps(original, indent=2) + "\n").encode()).hexdigest()
    ):
        raise ValueError("Published language audit changed")
    entries = data["families"]
    ref = entries["minillm"]["columns"]
    weights = resamples(WINDOWS)
    vectors = {"reference": vector(ref, weights, teacher=True)}
    vectors.update({key: vector(e["columns"], weights) for key, e in entries.items()})
    panel = {}
    for key, v in vectors.items():
        item = entries.get(key)
        cols = item["columns"] if item else ref
        out = panel[key] = {
            "mode": item["mode"] if item else "fp16_reference",
            "ppl_kl_source": distribution_source(key),
            "native_ppl_kl_available": key not in DENSE_CHECK,
            "live_speculative_trace": key in TRACE,
            "ppl": estimate(np.exp(v["nll"])),
            "accuracy_pct": estimate(v["accuracy"]),
            "agreement_pct": estimate(v["agreement"]),
            "kl_from_fp16_nats": estimate(v["kl"]),
            "correct": sum(cols["selected_correct" if item else "fp16_correct"]),
            "matches": sum(cols["selected_matches"]) if item else N,
        }
        if item:
            out.update(
                vs_fp16=paired(v, vectors["reference"]),
                dense_correct=sum(cols["dense_correct"]),
                dense_matches=sum(cols["dense_matches"]),
                different_from_dense=sum(cols["selected_differs"]),
            )
            if key in DENSE_CHECK:
                field = dropped_labels(key)
                out[field] = sum(item["evidence"][field])
            if key == "tqllm":
                out["screen_top1_differs_from_selected"] = sum(
                    item["evidence"]["screen_top1_differs_from_selected"]
                )
    old = original["policies"][lock()["candidate"]]
    primary = panel["minillm"]
    if (
        original["ids_sha256"] != IDS_SHA
        or (
            original["window_length"],
            original["excluded_prefix"],
            original["complete_windows"],
        )
        != (LENGTH, START, WINDOWS)
        or old["positions"] != N
        or old["fp16_correct"] != panel["reference"]["correct"]
        or not math.isclose(
            old["fp16_perplexity"], panel["reference"]["ppl"]["value"], rel_tol=2.0e-7
        )
        or not math.isclose(
            old["dense_perplexity"], primary["ppl"]["value"], rel_tol=2.0e-7
        )
        or not math.isclose(
            old["mean_kl_from_fp16"],
            primary["kl_from_fp16_nats"]["value"],
            rel_tol=2.0e-6,
        )
        or old["dense_correct"] != primary["dense_correct"]
        or old["selected_correct"] != primary["correct"]
        or old["dense_top1_matches_fp16"] != primary["dense_matches"]
        or old["selected_top1_matches_fp16"] != primary["matches"]
        or old["selected_differs_from_dense"] != primary["different_from_dense"]
    ):
        raise ValueError(
            "The primary scorer did not reproduce the original language audit"
        )
    comparisons = {
        a: {
            b: {
                "ppl_kl_sources": [distribution_source(a), distribution_source(b)],
                **paired(vectors[a], vectors[b]),
            }
            for b in (*lock()["families"], "minillm")
            if a != b
        }
        for a in OURS
    }
    return panel, comparisons


def generation(primary, secondary):
    """Use the original two timed splits and keep the additional 581 math grades untimed."""
    study = lock()
    timed = study["protocol"]["held_out_timing"]
    extra = "extra_math"
    side = secondary["paired_measurements"]
    if (
        secondary["holdout_sha256"] != LOCK_SHA
        or secondary["rivals"] != study["families"]
    ):
        raise ValueError("Different comparison panel")
    outputs = {}
    expected = {"reference": "reference", "minillm": study["candidate"]}
    for samples, names in (
        (primary, study["families"]),
        (side, {"dual3": "dual3", "fixed3": "fixed3"}),
    ):
        if samples["policies"] != {**expected, **names} or samples["timed"] != timed:
            raise ValueError("Unexpected speed policies or splits")
        for name in samples["policies"]:
            groups = {}
            for key in [*timed, extra]:
                group = samples["groups"][key]
                n = study["protocol"]["inputs"][key]["count"]
                if (
                    group["requests"] != n
                    or group["prompt_tokens"] != primary["groups"][key]["prompt_tokens"]
                ):
                    raise ValueError("Different request set")
                row = groups[key] = group["by_family"][name]
                if any(len(v) != n for v in row.values()) or (key in timed) != (
                    "wall_ms" in row
                ):
                    raise ValueError("Incorrect request count or timing")
                if not set(row["passed"]) <= {0, 1} or (
                    name == "reference" and any(row["answer"])
                ):
                    raise ValueError("Bad grades or FP16 identity")
                if any(not (0 < ms < math.inf) for ms in row.get("wall_ms", [])):
                    raise ValueError("Nonpositive or nonfinite request timing")
            if name in outputs and outputs[name] != groups:
                raise ValueError("Changed primary data in three-bit comparison")
            outputs[name] = groups
    speed = {}
    for name, rows in outputs.items():
        ins, maths = timed
        wall = math.fsum(ms for key in timed for ms in rows[key]["wall_ms"]) / 1000
        tokens = sum(sum(rows[key]["visible"]) for key in timed)
        ok = sum(sum(rows[key]["passed"]) for key in timed)
        speed[name] = {
            "visible_tokens": tokens,
            "seconds": wall,
            "tokens_s": tokens / wall,
            "correct_s": ok / wall,
            "instructions_passed": sum(rows[ins]["passed"]),
            "math_passed": sum(rows[maths]["passed"]) + sum(rows[extra]["passed"]),
            "fp16_identical_replies": sum(g["answer"].count(0) for g in rows.values()),
            "capped_timed": sum(sum(rows[key]["capped"]) for key in timed),
        }

    def marks(family, groups):
        return [outputs[family][g]["passed"] for g in groups]

    # Independently recompute the speed intervals using per-request multiplicities.
    # Resample within each timed task, and reselect the fastest rival in every draw.
    families = (*study["families"], *OURS)
    rng = np.random.default_rng(SEED)
    totals = np.zeros((REPS + 1, 3 * len(families)))
    for key in timed:
        rows = np.array(
            [
                outputs[f][key][column]
                for column in ("visible", "passed", "wall_ms")
                for f in families
            ],
            dtype=np.float64,
        ).T
        totals += (resamples(len(rows), rng) * len(rows)) @ rows
    tok, ok, ms = np.hsplit(totals, 3)
    panel = {"visible": tok / ms, "successful": ok / ms}

    fastest = max(study["families"], key=lambda f: speed[f]["tokens_s"])
    for name in OURS:
        speed[name]["paired_grades"] = {
            rival: {
                task: grade(marks(name, groups), marks(rival, groups))
                for task, groups in (
                    ("instructions", [timed[0]]),
                    ("math", [timed[1], extra]),
                )
            }
            for rival in ("reference", "minillm", *study["families"])
            if rival != name
        }
        policy = study["candidate"] if name == "minillm" else name
        stats = secondary["cohorts"]["all"][policy]
        for metric, k in (("visible", "tokens_s"), ("successful", "correct_s")):
            rates = stats[metric]
            base = speed[name][k]
            for rival in study["families"]:
                if not math.isclose(
                    rates["competitors"][study["families"][rival]],
                    speed[rival][k],
                    rel_tol=1e-10,
                ):
                    raise ValueError("Competitor rate mismatch")
            if not math.isclose(rates["candidate_" + k], base, rel_tol=1e-10):
                raise ValueError("Candidate rate mismatch")
            values = panel[metric]
            best = values[:, : len(study["families"])].max(axis=1)
            ratio = values[:, families.index(name)] / best
            ci = np.quantile(ratio[1:], [0.025, 0.975])
            if not math.isclose(
                ratio[0], rates["speedup"], rel_tol=1.0e-10
            ) or not np.allclose(
                ci, rates["speedup_95_reselecting_fastest"], rtol=1.0e-10, atol=1.0e-10
            ):
                raise ValueError(
                    "Frozen timing interval does not match request samples"
                )
            speed[name][k + "_vs_best"] = rates["speedup"]
            speed[name][k + "_vs_best_95"] = rates["speedup_95_reselecting_fastest"]
    return speed, fastest


def report(data, evidence):
    primary = read(evidence / "samples.json")
    secondary = read(evidence / "secondary-panel.json")["panel277"]
    previous = read(evidence / "costs" / "precision.json")["language"]
    wiki, comparisons = quality(data, previous)
    rates, fastest = generation(primary, secondary)
    return {
        "note": "Supplementary, collected after the freeze. Speed and task metrics come from held-out generation. WikiText uses an independent forced token stream. Dense readouts are diagnostics for shortlist targets.",
        "lock": LOCK_SHA,
        "ids": IDS_SHA,
        "windows": WINDOWS,
        "length": LENGTH,
        "excluded_prefix": START,
        "labels": N,
        "paired_window_bootstrap": {"replicates": REPS, "seed": SEED},
        "fastest_competitor": fastest,
        "generation": {"timed": 563, "instructions": 225, "math": 919, "total": 1144},
        "panel": {k: {"generation": rates[k], "wikitext": v} for k, v in wiki.items()},
        "paired_wikitext_differences": comparisons,
    }


def same_results(a, b):
    """Permit rounding differences from BLAS and elementary math across CPU builds."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_results(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(
            same_results(u, v) for u, v in zip(a, b, strict=True)
        )
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1.0e-11, abs_tol=1.0e-11)
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", type=Path, help="Package a new, complete private scorer directory"
    )
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    columns = args.out / "windows.json"
    aggregate = args.out / "results.json"
    if args.work:
        data = pack(args.work)
        output = report(data, args.evidence)
        args.out.mkdir(parents=True, exist_ok=True)
        if columns.exists() or aggregate.exists():
            raise FileExistsError("Choose an empty output directory")
        write(columns, data)
        write(aggregate, output)
    else:
        output = report(read(columns), args.evidence)
        if not same_results(read(aggregate), output):
            raise ValueError("Published results changed")
        print(
            "Verified frozen generation samples, common FP16 reference, window totals and paired comparisons."
        )
    for key, entry in output["panel"].items():
        w = entry["wikitext"]
        print(
            key,
            round(entry["generation"]["tokens_s"], 2),
            *(
                round(w[k]["value"], 6)
                for k in ("ppl", "accuracy_pct", "agreement_pct", "kl_from_fp16_nats")
            ),
        )

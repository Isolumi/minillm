"""Translate projection times and progress into whole-request sensitivity estimates."""

import argparse
import json
import math
from pathlib import Path

TABLES = (
    "token_table4",
    "mask4",
    "pool4",
    "staged4",
    "staged_draft4",
    "sender4",
    "paired4",
    "draft_tiles4",
    "concurrent4",
    "retimed4",
    "prompt_tiles4",
)
COMPACT = (
    "packed4",
    "lean4",
    "stripe4",
    "ahead4",
    "rotary4",
    "prefix4",
    "nonterminal4",
    "draft_mlp4",
    "bridge4",
    "preview4",
    "qkv4",
    "extended4",
    "recycle4",
    "parallel4",
    "fp8_bridge4",
    "prompt_graph4",
    *TABLES,
)
PROJECTIONS = ("qkv", "out", "gate_up", "down")


def stream_times(profile, read, reuse):
    """Compare packed bytes with measured read throughput and the same-kernel controls."""
    gb_s = read["read"]["gb_s"]
    if not math.isfinite(gb_s) or gb_s <= 0:
        raise ValueError("Expected positive read throughput")
    items = {}
    for k in PROJECTIONS:
        blob = reuse[k]
        size = blob["weight_bytes"] + blob["scale_bytes"]
        source = read["projection"][k]
        if source.get("striped", False) != blob.get("striped", False):
            raise ValueError("Mismatched projection stripes")
        for flag in ("striped_mlp", "staged", "tuned_qkv"):
            if source.get(flag, False) != blob.get(flag, False):
                raise ValueError(f"Mismatched {k} kernel schedule for {flag}")
        if source.get("scale_bits_per_layer") != blob.get("scale_bits_per_layer"):
            raise ValueError("Mismatched projection scale layouts")
        if size != source["payload_bytes"] or not blob["identical_bytes"]:
            raise ValueError("Projection payload or output check differs")
        items[k] = {
            "bytes": size,
            "observed_ms": profile[k],
            "one_read_ms": size / 1e6 / gb_s,
            **{f"{name}_ms": row["median_ms"] for name, row in blob["timings"].items()},
        }
    for label, fields in (("mlp", ("gate_up", "down")), ("all", PROJECTIONS)):
        items[label] = {k: sum(items[g][k] for g in fields) for k in items[fields[0]]}
    for item in items.values():
        item["effective_gb_s"] = item["bytes"] / 1e6 / item["observed_ms"]
    return items


def estimate(d, *, saved_ms=0, extra_decisions=0):
    """Hold TTFT, visible reply lengths and stops fixed. Allow fractional pass counts."""
    decisions = d["decisions"]
    current = decisions / d["passes"]
    step = d["pass_ms"] - saved_ms
    progress = current + extra_decisions
    if not (step > 0 and 1 <= progress <= 32):
        raise ValueError("Invalid pass time or mean progress")
    passes = decisions / progress
    seconds = d["ttft_seconds"] + passes * step / 1000
    return {"ms_per_pass": step, "decisions_per_pass": progress, "seconds": seconds}


def model(trial, profile, read, reuse):
    d = trial["decode"]
    projections = stream_times(profile, read, reuse)
    cases = {
        "observed": estimate(d),
        "save_100us": estimate(d, saved_ms=0.1),
        "save_10pct_per_pass": estimate(d, saved_ms=0.1 * d["pass_ms"]),
        "plus_half_a_decision": estimate(d, extra_decisions=0.5),
        "plus_one_decision": estimate(d, extra_decisions=1),
    }
    for key in ("mlp", "all"):
        data = projections[key]
        saved = data["observed_ms"] - data["one_read_ms"]
        cases[f"{key}_at_read_rate"] = estimate(d, saved_ms=saved)
    if not math.isclose(cases["observed"]["seconds"], trial["seconds"]):
        raise ValueError("Pass accounting must reproduce wall time")
    for row in cases.values():
        row["tokens_s"] = trial["visible_tokens"] / row["seconds"]
        row["speedup"] = trial["seconds"] / row["seconds"]
    return {
        "scope": (
            "The observed row reconstructs measured wall time. Other rows hold prompt time, "
            "reply lengths and stops fixed and change one mean. They allow fractional passes. "
            "Read-rate scenarios substitute one sequential weight stream at measured read "
            "bandwidth for the sampled projection durations. We assume no overlap or extra "
            "traffic. Physical page reuse only diagnoses memory sensitivity."
        ),
        "projection_timings": projections,
        "scenarios": cases,
        "extra_decisions_to_pay_for_100us": d["decisions_per_pass"] * 0.1 / d["pass_ms"],
        "affordable_ms_for_one_extra_decision": d["pass_ms"] / d["decisions_per_pass"],
    }


def precision_costs(trials, gb_s, goal, *, compact_bytes=None, precomputed_bytes=None):
    """Price a single sweep of only the decoder matrices at three precisions."""
    if not (math.isfinite(gb_s) and gb_s > 0 and math.isfinite(goal) and goal > 0):
        raise ValueError("Invalid measured read rate or goal")
    # Per layer: QKV, output projection, gate and up, down.
    weights = 36 * 4096 * (6144 + 4096 + 2 * 12288 + 12288)
    sizes = {"FP16": weights * 2, "FP8": weights, "NVFP4": weights // 16 * 9}
    if any(k in trials for k in COMPACT):
        if compact_bytes is None or not weights // 64 * 35 <= compact_bytes <= sizes["NVFP4"]:
            raise ValueError("Expected measured compact projection bytes")
        sizes["NVFP4_compact"] = compact_bytes
        if any(k in trials for k in TABLES):
            if precomputed_bytes not in {6144 * 4096 // 64 * b for b in (35, 36)}:
                raise ValueError("Expected the skipped first QKV weight size")
            sizes["NVFP4_table"] = compact_bytes - precomputed_bytes
    result = {
        "scope": (
            "Optimistic thought experiment. Stream the four decoder matrices per layer once at "
            "the measured read rate. Keep each policy's prefill, replies and stops. All other "
            "decode costs including attention, output head and drafting are free. This is "
            "neither a hardware bound nor a prediction of acceptance at another precision."
        ),
        "projection_weights": weights,
        "bytes": sizes,
        "read_gb_s": gb_s,
        "target_tokens_s": goal,
        "policies": {},
    }
    for name, precision in (
        ("half", "FP16"),
        ("halfspine", "FP16"),
        ("compact", "FP8"),
        ("quick4", "NVFP4"),
        ("spine4", "NVFP4"),
        ("fixed4", "NVFP4"),
        ("adaptive4", "NVFP4"),
        *((k, "NVFP4_table" if k in TABLES else "NVFP4_compact") for k in COMPACT),
    ):
        if name not in trials:
            continue
        trial = trials[name]
        d = trial["decode"]
        visible = trial["visible_tokens"]
        decode_ms = 1000 * (visible / goal - d["ttft_seconds"])
        read_ms = sizes[precision] / 1e6 / gb_s
        observed = d["decisions"] / d["passes"]
        result["policies"][name] = {
            "precision": precision,
            "measured_decisions_per_pass": observed,
            "measured_ms_per_pass": d["pass_ms"],
            "projection_read_ms": read_ms,
            "ms_available_at_current_progress": decode_ms / d["passes"] if decode_ms > 0 else None,
            "decisions_per_pass_if_only_reading": (
                read_ms * d["decisions"] / decode_ms if decode_ms > 0 else None
            ),
            "decisions_per_pass_at_current_cost": (
                d["pass_ms"] * d["decisions"] / decode_ms if decode_ms > 0 else None
            ),
            "tokens_s_if_only_reading": visible
            / (d["ttft_seconds"] + d["passes"] * read_ms / 1000),
        }
    return result


def fallback_costs(guard, trial, reference, precision):
    """Apply measured candidate costs to an FP16 reference-length thought experiment."""
    total = guard["groups"]["total"]
    if (
        total["requests"] != reference["requests"]
        or total["decisions"] != reference["visible_tokens"] - reference["at_limit"]
        or not 0 < total["passes"] <= total["decisions"]
        or not 0 <= total["mismatched_passes"] <= total["passes"]
    ):
        raise ValueError("Fallback pass counts do not match the reference")
    visible = reference["visible_tokens"]
    base = trial["decode"]
    step = base["pass_ms"]
    read_ms = precision["bytes"]["FP16"] / (precision["read_gb_s"] * 1e6)
    full = 1000 * base["ttft_seconds"] + total["passes"] * step
    spare = 1000 * visible / precision["target_tokens_s"] - full

    def price(n):
        if not 0 <= n <= total["passes"]:
            raise ValueError("Invalid number of routed passes")
        return {
            "routed_passes": n,
            "fraction": n / total["passes"],
            "affordable_ms_per_rerun": spare / n if n else None,
            "tokens_s_with_extra_read": 1000 * visible / (full + n * read_ms),
        }

    wrong = total["mismatched_passes"]
    return {
        "scope": (
            "Reprice the draft's forced FP16 paths at the measured mean candidate pass cost. "
            "Keep measured prompt time and grant a correct first token, reference context, "
            "perfect correction and free scoring. Charge just one FP16 decoder matrix read "
            "per flagged pass at measured read bandwidth. The oracle only routes passes "
            "containing a mismatch. The advance oracle even skips the original pass. "
            "These are hypothetical costs on fixed paths, without FP16 KV reconstruction."
        ),
        "passes": total["passes"],
        "visible_tokens": visible,
        "tokens_s_without_extra_read": 1000 * visible / full,
        "fp16_read_ms": read_ms,
        "fraction_of_passes_affordable": max(0, min(1, spare / (read_ms * total["passes"]))),
        "oracle": price(wrong),
        "advance_oracle_tokens_s": 1000 * visible / (full + wrong * (read_ms - step)),
        "gates": {k: price(v["passes"]) for k, v in total["gates"].items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "profile", "bandwidth", "reuse", "out"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--fallback", type=Path)
    args = cli.parse_args()
    study, profile, read, reuse = [
        json.loads(p.read_bytes()) for p in (args.study, args.profile, args.bandwidth, args.reuse)
    ]
    cohort = profile.get("cohort", "primary")
    if cohort not in ("primary", "fresh"):
        raise ValueError("Unknown profile workload")
    panel = study["fresh_panel" if cohort == "fresh" else "selection"]
    key = panel["candidate"]
    if profile["trial_sha"] not in {s["sha256"] for s in study["sources"][key]}:
        raise ValueError("Profile must use the timed candidate")
    if read.get("policy", key) != key:
        raise ValueError("Bandwidth must use the selected verifier")
    trial = study["timing"][cohort][key]
    result = model(trial, profile["policies"][key]["mean_ms"], read, reuse)
    result["cohort"] = cohort
    skipped = read["projection"]["qkv"].get("precomputed_bytes", 0)
    full = result["projection_timings"]["all"]["bytes"] + skipped
    result["precision"] = precision_costs(
        study["timing"][cohort],
        read["read"]["gb_s"],
        2 * max(panel[cohort]["competitors"].values()),
        compact_bytes=full if key in COMPACT else None,
        precomputed_bytes=skipped,
    )
    precision = result["precision"]["policies"][key]["precision"]
    if result["precision"]["bytes"][precision] != result["projection_timings"]["all"]["bytes"]:
        raise ValueError("The projection payload does not match Qwen3-8B")
    if args.fallback:
        guard = json.loads(args.fallback.read_bytes())
        sources = {s["sha256"] for s in study["sources"]["reference"]}
        if guard["policy"] != key or guard["reference_sha"] not in sources:
            raise ValueError("Fallback probe must use the same policy and reference")
        result["fallback"] = fallback_costs(
            guard, trial, study["timing"][cohort]["reference"], result["precision"]
        )
    with args.out.open("x") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
        dest.write("\n")

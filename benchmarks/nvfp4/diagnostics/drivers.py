"""Separate progress per pass from cost per pass in a completed comparison."""

import argparse
import json
import math
from pathlib import Path


def split(local, other, counts):
    """Decompose the measured ratio exactly, without using any profiling times.

    The two engines can produce different lengths and stop at different points.
    Per-pass wall time here includes each engine's own amortized prefill. The
    separate decode-only measurements do not enter this identity.
    """
    budget = local["decode"]
    n = budget["passes"]
    m = sum(r["raw"].get("drafts", r["raw"].get("passes", 0)) for r in counts)
    decisions = sum(r["returned_decisions_after_prefill"] for r in counts)
    matched = sum(r["matched_requests"] for r in counts)
    if matched != other["requests"] or matched != local["requests"]:
        raise ValueError("The counter replay must cover the timed requests")
    # One prompt decision is already in prefill. A limit hit has no sampled stop ID.
    if (
        decisions != other["visible_tokens"] - other["at_limit"]
        or budget["decisions"] != local["visible_tokens"] - local["at_limit"]
        or not 0 < m <= decisions
        or not 0 < n <= budget["decisions"]
    ):
        raise ValueError("Counters do not match returned tokens and stops")
    progress = (budget["decisions"] / n) / (decisions / m)
    cost = (other["seconds"] / m) / (local["seconds"] / n)
    visible = (local["visible_tokens"] / budget["decisions"]) / (
        other["visible_tokens"] / decisions
    )
    ratio = local["tokens_s"] / other["tokens_s"]
    if not math.isclose(progress * cost * visible, ratio):
        raise ValueError("Decomposition does not reproduce measured speed")
    return {
        "candidate_passes": n,
        "rival_passes": m,
        "candidate_decisions_per_pass": budget["decisions"] / n,
        "rival_decisions_per_pass": decisions / m,
        "candidate_wall_ms_per_pass": 1000 * local["seconds"] / n,
        "rival_wall_ms_per_pass": 1000 * other["seconds"] / m,
        "progress_ratio": progress,
        "wall_cost_ratio": cost,
        "visible_token_correction": visible,
        "tokens_s_ratio": ratio,
    }


def same_replies(candidate, ours, rival):
    """Compare pass counts while replaying identical FP16 decisions, including stops."""
    if not ours["reference_sha"] or ours["reference_sha"] != rival["reference_sha"]:
        raise ValueError("Expected the same FP16 replay source")
    if set(rival["groups"]) != {"instructions", "math"}:
        raise ValueError("Incomplete reference stream")

    def rates(n, a, b):
        if not (0 < a <= n and 0 < b <= n):
            raise ValueError("Invalid number of passes for this stream")
        return {
            "decisions_after_prefill": n,
            "candidate_passes": a,
            "rival_passes": b,
            "candidate_decisions_per_pass": n / a,
            "rival_decisions_per_pass": n / b,
            "progress_ratio": b / a,
        }

    total = local_passes = other_passes = 0
    groups = {}
    for group, b in rival["groups"].items():
        a = ours["groups"][group][candidate]
        if any(a[k] != b[k] for k in ("requests", "decisions_after_prefill")):
            raise ValueError("Reference replay lengths differ")
        n = b["decisions_after_prefill"]
        groups[group] = rates(n, a["passes"], b["passes"])
        total += n
        local_passes += a["passes"]
        other_passes += b["passes"]
    return {
        "reference_sha": ours["reference_sha"],
        "primary": rates(total, local_passes, other_passes),
        **groups,
    }


def sensitivity(local, phases, profile):
    """Change one time component at a time at fixed outputs and acceptance."""
    budget = local["decode"]
    if phases["passes"] != budget["passes"] or not math.isclose(
        phases["decisions_per_pass"], budget["decisions_per_pass"]
    ):
        raise ValueError("Phase replay changed the accepted path")
    first = budget["ttft_fraction"]
    # Attribute decode time using shares from an instrumented replay. The
    # MLP subset uses the sampled profile's split *within* verification.
    shares = {"prefill": first}
    for key, ms in phases["milliseconds"].items():
        shares[key] = (1 - first) * ms / phases["gpu_ms"]
    if not math.isclose(sum(shares.values()), 1.0):
        raise ValueError("Incomplete phase split")
    for key in ("mlp_projections", "attention", "target_head_and_rerank"):
        shares[key] = shares["verify"] * profile[key] / profile["verifier"]
    return {
        key: {
            "wall_share": share,
            "speedup_if_time_reduced_by_10pct": 1 / (1 - 0.1 * share),
            "speedup_if_time_halved": 1 / (1 - 0.5 * share),
        }
        for key, share in shares.items()
    }


def report(study, phases, profile, counters):
    cohort = profile.get("cohort", "primary")
    if cohort not in ("primary", "fresh") or cohort != phases.get("cohort", "primary"):
        raise ValueError("Phase and kernel replays must cover the same workload")
    panel = "fresh_panel" if cohort == "fresh" else "selection"
    candidate = study[panel]["candidate"]
    table = study["timing"][cohort]
    local = table[candidate]
    signatures = {r["sha256"] for r in study["sources"][candidate]}
    if phases["trial_sha"] != profile["trial_sha"] or profile["trial_sha"] not in signatures:
        raise ValueError("Profile the same candidate trial included in the comparison")
    result = {
        "candidate": candidate,
        "profile_trial_sha": profile["trial_sha"],
        "cohort": cohort,
        "scope": f"{cohort.capitalize()} workload, amortized wall time including prefill. Ratios multiply.",
        "sensitivity_note": (
            "Estimates at fixed replies and pass counts. The last three rows are subsets of "
            "verify. The fractions use phase and kernel replays, not direct wall measurements."
        ),
        "sensitivity": sensitivity(
            local, phases["policies"][candidate]["all"], profile["policies"][candidate]["mean_ms"]
        ),
        "comparisons": {},
    }
    for check in counters:
        name = check["policy"]
        if name in result["comparisons"]:
            raise ValueError("Duplicate counter replay")
        groups = check["groups"]
        other = table[name]
        sources = {r["sha256"] for r in study["sources"][name]}
        if set(groups) != set(local["groups"]) or any(
            r["trial_sha"] not in sources for r in groups.values()
        ):
            raise ValueError("Wrong workload or source trial for the counters")
        result["comparisons"][name] = {
            cohort: split(local, other, groups.values()),
            **{
                key: split(local["groups"][key], other["groups"][key], [value])
                for key, value in groups.items()
            },
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "phases", "profile", "out"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("counts", nargs="+", type=Path)
    cli.add_argument(
        "--forced", type=Path, nargs="+", help="MiniLLM replay followed by vLLM replays"
    )
    args = cli.parse_args()
    counters = [json.loads(path.read_bytes()) for path in args.counts]
    data = report(
        json.loads(args.study.read_bytes()),
        json.loads(args.phases.read_bytes()),
        json.loads(args.profile.read_bytes()),
        counters,
    )
    if args.forced:
        ours, *others = [json.loads(path.read_bytes()) for path in args.forced]
        if not others:
            cli.error("--forced needs at least one rival replay")
        for other in others:
            name = other["policy"]
            counter = next(
                (r for r in counters if r["policy"] == name),
                None,
            )
            if counter is None or any(
                v["trial_sha"] != counter["groups"][g]["trial_sha"]
                for g, v in other["groups"].items()
            ):
                raise ValueError("Forced replay must match the counter trial")
            entry = data["comparisons"][name]
            if "same_replies" in entry:
                raise ValueError("Duplicate forced replay")
            entry["same_replies"] = same_replies(data["candidate"], ours, other)
    with args.out.open("x") as dest:
        json.dump(data, dest, indent=2, allow_nan=False)
        dest.write("\n")

"""Check inputs, outputs, and timing boundaries before comparing independent launches."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from benchmarks.forktree.data import digest
from benchmarks.forktree.engine import REQUEST
from benchmarks.forktree.native import CONTEXT, VOCAB

STOPS = frozenset(REQUEST["stop_ids"])


def sequence(row):
    stop = row["terminal_id"]
    return row["output_ids"] + ([] if stop is None else [stop])


def validate(batch, group, cases, rows, *, limit=None, capacity=CONTEXT):
    if limit is None:
        limit = 128 if group == "short" else 512
    if batch["input_sha"] != digest(cases) or batch["limit"] != limit:
        raise ValueError(f"Wrong input set or token limit for {group}")
    for case, row in zip(cases, rows, strict=True):
        prompt_size = len(case["prompt"])
        if (
            case["index"] != row["index"]
            or row.get("prompt_length", prompt_size) != prompt_size
            or prompt_size + limit > capacity
            or row.get("cached_tokens", 0)
        ):
            raise ValueError(f"Changed prompt or prefix reuse in {group}")
        visible, stop = row["output_ids"], row["terminal_id"]
        if any(x in STOPS or not 0 <= x < VOCAB for x in visible):
            raise ValueError("Invalid token in visible reply")
        if (stop is None and len(visible) != limit) or (
            stop is not None and (stop not in STOPS or len(visible) >= limit)
        ):
            raise ValueError("Invalid stop or truncated reply")
        if not math.isfinite(row["total_ms"]) or row["total_ms"] <= 0:
            raise ValueError("Invalid request duration")
        if "block_lengths" in row:
            steps = row["block_lengths"]
            if (
                not 0 < row["ttft_ms"] <= row["total_ms"]
                or len(steps) != len(row["lookup_rounds"])
                or 1 + sum(steps) != len(sequence(row))
                or any(s < 1 or s > 32 for s in steps)
            ):
                raise ValueError("Invalid pass accounting")


def average(launches):
    """Average per-request wall time only when all greedy replies and stops match."""
    result = []
    for trials in zip(*launches, strict=True):
        first = trials[0]
        for row in trials[1:]:
            if row["index"] != first["index"] or sequence(row) != sequence(first):
                raise ValueError("Greedy output changed between launches")
            if any(row.get(k) != first.get(k) for k in ("block_lengths", "lookup_rounds")):
                raise ValueError("Accepted path changed between launches")
        mean = dict(first, total_ms=fmean(row["total_ms"] for row in trials))
        if "block_lengths" in first:
            mean["ttft_ms"] = fmean(row["ttft_ms"] for row in trials)
        result.append(mean)
    return result


def external(data, name):
    if not (
        data["engine"] == name
        and data["batch_size"] == 1
        and data["greedy"]
        and not data["thinking"]
        and not data["prefix_reuse"]
        and set(data["stop_ids"]) == STOPS
        and data["context"] == CONTEXT
        and data["configuration"]["input_tokenizer_revision"] == REQUEST["revision"]
    ):
        raise ValueError("Rival settings or input tokenizer changed")


def portable(x):
    if isinstance(x, dict):
        return {k: portable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [portable(v) for v in x]
    if isinstance(x, str) and x.startswith("/"):
        return Path(x).name
    return x


def frozen_settings(plan, name):
    if name == plan["candidate"]:
        return plan["settings"], plan["fingerprints"]
    for key, engine in plan["families"].items():
        if engine == name:
            item = plan["family_settings"][key]
            return item["configuration"], item["runtime"]
    return None


def repeat_counts(first, second):
    """Count whole reply changes separately from scheduling differences."""
    replies = paths = 0
    for a, b in zip(first, second, strict=True):
        if a["index"] != b["index"]:
            raise ValueError("Request order changed across launches")
        if sequence(a) != sequence(b):
            replies += 1
        elif any(a.get(k) != b.get(k) for k in ("block_lengths", "lookup_rounds")):
            paths += 1
    return {"requests": len(first), "changed_replies": replies, "path_only": paths}


def resolve_runs(name, runs, protocol, repeats):
    """Use the first complete launch if the frozen protocol predeclares that rule."""
    groups = list(protocol["held_out_timing"])
    if "extra_math" in protocol["inputs"]:
        groups.append("extra_math")
    count = protocol["independent_launches_per_engine"]
    if any(len(runs.get(g, ())) != count for g in groups):
        raise ValueError(f"Missing or extra frozen launch for {name}")
    if protocol.get("on_disagreement") != "first_complete_launch" or repeats is None:
        return {}
    if count != 2:
        raise ValueError("The separate-launch comparison requires exactly two runs")
    return resolve_pair(name, runs, groups, repeats)


def resolve_pair(name, runs, groups, repeats):
    """Keep complete launches together, including tasks with unchanged replies."""
    if any(len(runs.get(g, ())) != 2 for g in groups):
        raise ValueError(f"Incomplete pair of launches for {name}")
    counts = {g: repeat_counts(*runs[g]) for g in groups}
    changed = any(c["changed_replies"] or c["path_only"] for c in counts.values())
    repeats[name] = {
        "groups": counts,
        "aggregation": "first" if changed else "mean",
        "second": {g: runs[g][1] for g in groups} if changed else None,
    }
    # A change on even one task applies to the engine's entire pair.
    # Never choose a launch by its speed or average a subset of its rows.
    return {g: runs[g][0] for g in groups} if changed else {}


def resolve_screening(name, runs, proof, plan, log):
    """Check the order of the runs that originally selected each frozen challenger."""
    groups = ("instructions", "math")
    hashes = [[f["sha256"] for f in proof if g in f["timings"]] for g in groups]
    if not any(hashes):
        return {}
    key = next((k for k, engine in plan["families"].items() if engine == name), None)
    settings = plan["family_settings"][key] if key is not None else {}
    if "primary_sha256" in settings and hashes != [
        list(row) for row in zip(*settings["primary_sha256"], strict=True)
    ]:
        raise ValueError(f"Changed screening evidence or launch order for {name}")
    if max(map(len, hashes)) <= 1:
        return {}
    return resolve_pair(name, runs, groups, log)


def collect(name, files, inputs, *, plan=None, repeats=None, screening=None):
    frozen = frozen_settings(plan, name) if plan else None

    paths = []
    for source in map(Path, files):
        if source.is_dir():
            paths.extend(sorted(source.glob(f"{name}.*.results.json")))
        else:
            paths.append(source)
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError(f"Missing or duplicated files for {name}")
    runs, proof = defaultdict(list), []
    config = None
    runtime = None
    rival = False
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        if "groups" in data:
            if data["environment"]["model_revision"] != REQUEST["revision"]:
                raise ValueError("MiniLLM checkpoint changed")
            settings = data["policies"][name]
            batches = data["groups"]
            records = {g: b["rows"][name] for g, b in batches.items()}
        else:
            if data["group"] not in inputs or data["group"].startswith("dev_"):
                continue
            external(data, name)
            rival = True
            if screening is not None and data["group"] in ("instructions", "math"):
                packages = data["environment"]["packages"]
                if runtime is not None and runtime != packages:
                    raise ValueError(f"Changed screening runtime for {name}")
                runtime = packages
            settings = data["configuration"]
            batches = {data["group"]: data}
            rows = data["rows"]
            # The earlier torch.compile control always runs a DFlash chain.
            # It logged pass lengths before prompt copies were introduced.
            if (
                name == "p_fp8_draft8"
                and settings.get("draft") == "dflash"
                and settings.get("compiled") == "target and draft layers"
            ):
                for row in rows:
                    row.setdefault("lookup_rounds", [False] * len(row["block_lengths"]))
            records = {data["group"]: rows}
        if frozen and any(g in plan["protocol"]["inputs"] for g in batches):
            expected, env = frozen
            if portable(settings) != expected or any(
                data["environment"].get(k) != v for k, v in env.items()
            ):
                raise ValueError(f"Changed frozen engine settings for {name}")
        if config is not None and config != settings:
            raise ValueError(f"Changed configuration for {name}")
        config = settings
        for group, batch in batches.items():
            if group.startswith("dev_"):
                raise ValueError("Do not report development prompts as test prompts")
            rows = records[group]
            validate(batch, group, inputs[group], rows)
            runs[group].append(rows)
        proof.append(
            {
                "file": path.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "timings": {
                    g: {
                        "requests": len(rows),
                        "visible_tokens": sum(len(r["output_ids"]) for r in rows),
                        "wall_ms": sum(r["total_ms"] for r in rows),
                    }
                    for g, rows in records.items()
                },
            }
        )
    if not runs:
        raise ValueError(f"No scored runs for {name}")
    first = resolve_runs(name, runs, plan["protocol"], repeats) if frozen else {}
    if (
        rival
        and screening is not None
        and plan
        and plan["protocol"].get("initial_disagreement") == "first_complete_launch"
    ):
        first.update(resolve_screening(name, runs, proof, plan, screening))
    return {g: first[g] if g in first else average(v) for g, v in runs.items()}, proof

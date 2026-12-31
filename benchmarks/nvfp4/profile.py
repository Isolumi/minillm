"""Profile sampled GPU passes separately from the uninstrumented wall-clock trial."""

import hashlib
import json
import math
import statistics
from itertools import pairwise
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import all_ids
from benchmarks.forktree.engine import REQUEST

from .benchmark import CONTROL, POLICIES, parser, prepare_engine, variant

# Spread the samples over different KV lengths. Each window must be from
# a distinct request with no prompt-copy pass in the prefix or the window.
LENGTHS = {"instructions": (80, 146, 280, 365, 470, 560), "math": (155, 240)}
PASSES = 8
SHORTLIST_KERNELS = ("_shortlist", "_proposal_ids", "shortlist::pool_candidates")


def windows(trial, inputs, policy, *, fresh=False):
    for task in MIX:
        group = f"fresh_{task}" if fresh else task
        batch = trial["groups"][group]
        if batch["input_sha"] != digest(inputs[group]):
            raise ValueError("Wrong profile inputs")
        candidates = []
        rows = batch["rows"][policy]
        for index, (case, row) in enumerate(zip(inputs[group], rows, strict=True)):
            if row["index"] != case["index"]:
                raise ValueError("Changed request order")
            counts = row["block_lengths"]
            pos = len(case["prompt"])
            for step, n in enumerate(counts):
                if row["lookup_rounds"][step] or step + PASSES >= len(counts):
                    break
                if step and len(counts) >= 12:
                    end = pos + sum(counts[step : step + PASSES])
                    candidates.append((index, step, pos, end))
                pos += n
        seen = set()
        for target in LENGTHS[task]:
            i, j, lo, hi = min(
                (c for c in candidates if c[0] not in seen),
                key=lambda c: abs((c[2] + c[3]) / 2 - target),
            )
            seen.add(i)
            yield group, inputs[group][i], rows[i], j, lo, hi


def draft_cost(names, times, head, planner):
    """Partition the five-layer proposals. Keep older non-projected controls intact."""
    if not any(n.removeprefix("void ") in SHORTLIST_KERNELS for n in names[head + 1 : planner]):
        return {}
    projections = [
        i
        for i, n in enumerate(names[:head])
        if n.removeprefix("void ").startswith(
            ("product<", "staged::product<", "distributed", "fused_mlp")
        )
    ]
    if (
        len(projections) != 20 - int("_token_qkv" in names[:head])
        or "_norm" not in names[projections[-1] : head]
    ):
        return {}
    final = names.index("_norm", projections[-1], head)
    start = planner - int(names[planner - 1] == "prepare_edges")
    status = ["other"] * start
    for index in projections:
        status[index] = "products"
    for i, name in enumerate(names[:final]):
        if name.removeprefix("void ") in ("_decode", "draft::attend"):
            status[i] = "attention"
        if name == "_unit":
            j = next(
                k
                for k in range(i + 1, final)
                if names[k].removeprefix("void ") in ("_inject", "bridge::write")
            )
            status[i : j + 1] = ["bridges"] * (j + 1 - i)
    status[final : head + 1] = ["output"] * (head + 1 - final)
    for i in range(head + 1, start):
        if names[i].removeprefix("void ") in SHORTLIST_KERNELS:
            status[i] = "shortlist"
        elif names[i] in ("_dot_candidates", "_base_score"):
            status[i] = "rescore"
        else:
            status[i] = "edge_and_setup"
    return {
        **{
            f"proposal_{key}": sum(times[i] for i, v in enumerate(status) if v == key)
            for key in (
                "products",
                "attention",
                "bridges",
                "other",
                "output",
                "shortlist",
                "rescore",
                "edge_and_setup",
            )
        },
        "proposal_tree": sum(times[start : planner + 1]),
    }


def kernel_timeline(intervals):
    """Charge the overlapping part of a dependent launch to its earlier producer.

    The trace is in GPU start order. Keep every kernel, even a fully hidden one,
    because the phase boundaries depend on the launch sequence. Gaps have no owner.
    """
    previous = covered = -math.inf
    kernels = []
    overlap_us = 0.0
    for name, start, end in intervals:
        if not (math.isfinite(start) and math.isfinite(end) and previous <= start <= end):
            raise ValueError("Expected finite GPU intervals in start order")
        duration = max(0.0, end - max(start, covered))
        kernels.append((name, duration))
        overlap_us += end - start - duration
        previous, covered = start, max(covered, end)
    return kernels, overlap_us


def group_context(kernels):
    """Restore logical phase order after charging overlap in GPU start order."""
    names = [k.partition("(")[0].removeprefix("void ") for k, _ in kernels]
    if "draft::gather" not in names:
        return kernels
    # Only the cache fork indexes rotary tables here. It has two table
    # reads, two packs, two projections, a norm and a final KV write.
    begin = max(i for i, name in enumerate(names) if name.startswith("verifier::attend"))
    end = names.index("accept", begin)
    score, context = [], []
    for step, name in zip(kernels[begin:end], names[begin:end], strict=True):
        feature = (
            name.startswith(("draft::", "at::native::vectorized_gather_kernel"))
            or name in ("_norm", "_write_pair")
            or "indexSelect" in name
        )
        (context if feature else score).append(step)
    if len(context) != 8 or context[-1][0] != "_write_pair":
        raise ValueError("Unexpected draft context kernels")
    return [*kernels[:begin], *score, *context, *kernels[end:]]


def classify(kernels):
    """Attribute GPU execution only. Check the layout before using offsets."""
    kernels = group_context(kernels)
    names = [k.split("(")[0] for k, _ in kernels]
    t = [us / 1000 for _, us in kernels]
    plan = next(
        i
        for i, name in enumerate(names)
        if name in ("price_tree", "build_tree", "recycle_tree", "prepared_tree")
    )
    dot = names.index("_dot_candidates", plan)
    end = names.index("_write_pair")
    # The tiled attention kernel writes the packed input of the output
    # projection directly. Earlier NVFP4 variants have a separate pack.
    tiles = [i for i, name in enumerate(names) if "verifier::attend" in name]
    attn = tiles or [i for i, name in enumerate(names) if name == "_ordered"]
    # The deferred graph folds the residual into the next normalization.
    # Its final layer still ends in a standalone residual addition.
    deferred = names[dot + 1] == "_winner"
    fused = any(k.removeprefix("void ").startswith("fused_mlp") for k in names[plan:dot])
    stride = 11 - int(deferred) - int(bool(tiles)) - int(fused)
    if len(attn) != 36 or any(a + stride != b for a, b in pairwise(attn)):
        raise ValueError("Expected the 36-layer verification graph")
    table = names[attn[0] - 2] == "_token_qkv"
    first = attn[0] - 3 + int(table)
    after = attn[-1] + 8 - int(bool(tiles)) - int(fused)
    four = names[attn[1] - 3].startswith("void normalize")
    if not (plan < first < after < dot < end and names[end + 1 : end + 3] == ["accept", "compact"]):
        raise ValueError("Unexpected phase order")
    features = dot + (2 if deferred else 6)
    if not deferred and not names[features - 1].startswith("void at::native::reduce_kernel"):
        raise ValueError("Check the reranking kernel boundaries")
    extra_pack = int(four and not tiles)
    for i in attn:
        gate = names[i + 4 + extra_pack - int(fused)].removeprefix("void ")
        rotary = names[i - 1].removeprefix("void ").partition("<")[0]
        if rotary not in ("_epilogue", "verifier::rotary") or not gate.startswith(
            "fused_mlp" if fused else "silu_mul" if four else "_gate_fp8"
        ):
            raise ValueError(f"Check the projection kernel boundaries {names[i - 3 : i + 7]}")
    components = [sum(t[i - 3 + j] for i in attn) for j in range(stride)]
    # A first-layer gather counts as layer overhead, outside the matmuls.
    qkv = components[1] - (t[first] if table else 0)
    out = components[4 + extra_pack]
    gate = components[6 + extra_pack]
    down = components[8 + extra_pack - int(fused)] if four else sum(components[8:10])
    attention = components[3]
    layer_other = sum(t[first:after]) - qkv - out - gate - down - attention
    # Draft head is the last draft GEMM before candidate selection.
    head = max(
        i
        for i in range(plan)
        if names[i].startswith(("void product<16", "void product<32"))
        or names[i].startswith(("nvjet_", "sm89_"))
    )
    return {
        **draft_cost(names, t, head, plan),
        "draft_and_head": sum(t[: head + 1]),
        "search": sum(t[head + 1 : plan + 1]),
        "setup": sum(t[plan + 1 : first]),
        "qkv": qkv,
        "attention": attention,
        "out": out,
        "gate_up": gate,
        "down": down,
        "layer_other": layer_other,
        "target_head_and_rerank": sum(t[after:features]),
        "draft_features": sum(t[features : end + 1]),
        "commit_and_readback": sum(t[end + 1 :]),
        "verifier": sum(t[plan + 1 : features]),
        "mlp_projections": gate + down,
        "total": sum(t),
    }


def profile_window(p, case, row, start):
    output = [p.prefill(case["prompt"])]
    p.search.reset(case["prompt"], output[0], 512)

    def step(j):
        p.draft_graph.replay()
        p.target_graph.replay()
        result = p.search.result.tolist()
        assert result[0] == row["block_lengths"][j]
        output.extend(result[1 : result[0] + 1])

    for j in range(start):
        step(j)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for j in range(start, start + PASSES):
            step(j)
        torch.cuda.synchronize()
    if output != all_ids(row)[: len(output)]:
        raise ValueError("Profile no longer reproduces the timed output")
    events = sorted(
        (e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    if not events or len(events) % PASSES:
        raise ValueError("Incomplete CUDA trace")
    size = len(events) // PASSES
    measured = []
    for j in range(0, len(events), size):
        kernels, overlap = kernel_timeline(
            (e.name, e.time_range.start, e.time_range.end) for e in events[j : j + size]
        )
        costs = classify(kernels)
        costs["overlap"] = overlap / 1000
        costs["kernel_sum"] = costs["total"] + costs["overlap"]
        measured.append(costs)
    return measured


def means(values):
    return {k: statistics.mean(row[k] for row in values) for k in values[0]}


@torch.inference_mode()
def sample(p, trial, inputs, name, *, fresh=False):
    """Replay eight windows with the timed policy and reject a changed decision."""
    p.generate(REQUEST["ids"], 128)
    details = []
    for g, c, r, j, lo, hi in windows(trial, inputs, name, fresh=fresh):
        measured = profile_window(p, c, r, j)
        details.append(
            {
                "group": g,
                "index": c["index"],
                "first_pass": j,
                "start": lo,
                "end": hi,
                "mean_ms": means(measured),
            }
        )
        print(name, g, lo, hi, round(details[-1]["mean_ms"]["total"], 4), flush=True)
    return {
        "passes": len(details) * PASSES,
        "mean_ms": means([d["mean_ms"] for d in details]),
        "windows": details,
    }


def profile(args):
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    if any(trial["policies"].get(k) != POLICIES[k] for k in args.policies):
        raise ValueError("Profile requires the timed configurations")
    inputs = cases(args.fork, args.model, remaining=args.fresh)
    base, weights = prepare_engine(args)
    out = {
        "cohort": "fresh" if args.fresh else "primary",
        "trial_sha": hashlib.sha256(raw).hexdigest(),
        "policies": {},
    }
    try:
        for name in args.policies:
            p = variant(base, weights, name, args.pctree)
            out["policies"][name] = sample(p, trial, inputs, name, fresh=args.fresh)
    finally:
        base.close()
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("--fresh", action="store_true", help="Use only the two timed holdout groups")
    cli.add_argument(
        "--policies",
        nargs="+",
        choices=[
            name
            for name, cfg in POLICIES.items()
            if name == CONTROL or (cfg["target_nvfp4"] and cfg["draft_nvfp4"])
        ],
        default=[CONTROL, "both4"],
    )
    profile(cli.parse_args())

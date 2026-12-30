"""Replay the calibrated verifier's actual draft state with extra free tree slots."""

import hashlib
import json
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.native import WIDTH, check, pointers
from benchmarks.pctree.diagnostics.headroom import Probe, analyze, replay, summarize

from . import spine
from .benchmark import POLICIES, configure, parser, prepare_engine
from .coverage import Coverage, profile
from .diagnostics import recovery
from .diagnostics.prices import model
from .search import SHORTLIST, BucketSearch


class BucketProbe(Probe, BucketSearch):
    """Probe wraps BucketSearch.candidates to observe exactly the live shortlist."""


class SpineProbe(spine.Tree):
    """Observe the live causal tree, including its per-position gate query."""

    def __init__(self, engine, work):
        super().__init__(engine, work)
        self.weights = engine.spine.send, engine.spine.gains
        self.mapping = engine.mapping
        Probe.instrument(self, work, spine.SHORTLIST, depth=spine.DEPTH, name="spine.so")

    def plan(self, root, ids, values, bias, tree, *, query):
        super().plan(root, ids, values, bias, tree, query=query)
        self.ids, self.values, self.edge_query = ids, values, query
        check(self.extension.wider(*pointers(root, ids, values, bias, self.trace, self.edges)))


def perfect_stopping(trace):
    """Minimum passes if we could see the future and end any existing path early."""
    passes = [0] * (len(trace) + 1)
    for start in reversed(range(len(trace))):
        path, copy = trace[start]
        count = copy or 1 + sum(slot < WIDTH for slot in path)
        passes[start] = 1 + min(passes[start + 1 : start + count + 1])
    return passes[0]


def best_width_cost(trace, prices):
    """Oracle choosing a width before each pass. Commit the whole accepted path.

    Costs are multiples of one normal 32-node verification round. The copy
    path always uses the ordinary graph. At runtime the suffix is unknown.
    """
    cost = [0.0] * (len(trace) + 1)
    for i in reversed(range(len(trace))):
        path, copy = trace[i]
        if copy:
            cost[i] = 1 + cost[i + copy]
        else:
            cost[i] = min(
                price + cost[i + 1 + sum(slot < width for slot in path)]
                for width, price in prices.items()
            )
    return cost[0]


def stats(entries):
    result = summarize(entries)
    for width in (8, 16, 24):
        count = sum(replay(t, width) for t, _ in entries)
        result["passes"][width] = count
        result["decisions_per_pass"][width] = result["decisions"] / count
    # Sensitivity analysis, not measured runtimes of other graphs.
    result["adaptive_scenarios"] = []
    for prices in ({16: 0.95, 32: 1.0}, {32: 1.0, 64: 1.10}, {16: 0.95, 32: 1.0, 64: 1.10}):
        cost = sum(best_width_cost(t, prices) for t, _ in entries)
        result["adaptive_scenarios"].append(
            {
                "relative_pass_costs": prices,
                "oracle_decode_time_reduction": 1 - cost / result["passes"][WIDTH],
            }
        )
    lower = sum(perfect_stopping(trace) for trace, _ in entries)
    result["perfect_stopping_passes"] = lower
    result["perfect_stopping_decisions_per_pass"] = result["decisions"] / lower
    result["no_prompt_copies_passes"] = sum(
        replay([(path, 0) for path, _ in trace], WIDTH) for trace, _ in entries
    )
    return result


def price(report, rows):
    """Hold outputs and prefill fixed. What could we afford per wider pass?"""
    ttft = sum(row["ttft_ms"] for row in rows)
    decode = sum(row["total_ms"] for row in rows) - ttft
    visible = sum(len(row["output_ids"]) for row in rows)
    passes = sum(len(row["block_lengths"]) for row in rows)
    if passes != report["passes"][WIDTH] or passes < 1 or decode <= 0:
        raise ValueError("The replay must match the actual 32-slot pass count")
    current_ms = decode / passes

    def estimate(count):
        # When the number of passes decreases by 10%, each pass can
        # take 1/0.9 times as long before the speedup vanishes.
        return {
            "break_even_ms_per_pass": decode / count,
            "extra_us_per_pass_at_break_even": 1000 * (decode / count - current_ms),
            "tokens_s_at_unchanged_pass_time": 1000 * visible / (ttft + current_ms * count),
        }

    return {
        "width": {k: estimate(n) for k, n in report["passes"].items()},
        "perfect_stopping": estimate(report["perfect_stopping_passes"]),
    }


@torch.inference_mode()
def audit(args):
    blob = args.trial.read_bytes()
    trial = json.loads(blob)
    policy = args.policy
    cfg = POLICIES[policy]
    if not (
        trial["policies"].get(policy) == cfg and cfg["branches"] == 31 and cfg["temperature"] == 1.4
    ):
        raise ValueError("Expected the timed 32-slot tree")
    args.policies = [policy]
    inputs = cases(args.fork, args.model)
    results = {}
    coverage = {name: Coverage() for name in MIX}
    engine, weights = prepare_engine(args)
    try:
        if policy == "spine4":
            engine = engine.depth
            configure(engine, policy)
            probe = SpineProbe(engine, args.work)
        else:
            configure(engine, policy)
            probe = BucketProbe(
                engine.products.lib,
                engine.bucket_planner,
                weights,
                engine.mapping,
                branches=cfg["branches"],
                temperature=cfg["temperature"],
            )
            probe.instrument(args.work, SHORTLIST)
        engine.capture(search=probe, ordered=True, fast_context=True)
        for g in MIX:
            batch = trial["groups"][g]
            if batch["input_sha"] != digest(inputs[g]):
                raise ValueError(f"Invalid {g} prompts")
            results[g] = []
            for case, row in zip(inputs[g], batch["rows"][policy], strict=True):
                if case["index"] != row["index"]:
                    raise ValueError("Request order changed")
                if not row["block_lengths"]:
                    # An immediate stop has no draft calls, so analyze skips the observer.
                    coverage[g].edges.append([])
                results[g].append(
                    analyze(
                        engine, case["prompt"], row, batch["limit"], observe=coverage[g].observe
                    )
                )
            print(g, stats(results[g]), flush=True)
    finally:
        engine.close()
    if getattr(args, "paths", None):
        raw = {
            "policy": policy,
            "trial_sha": hashlib.sha256(blob).hexdigest(),
            "prompt_lengths": {k: [len(r["prompt"]) for r in inputs[k]] for k in results},
            "traces": {k: [trace for trace, _ in records] for k, records in results.items()},
        }
        with args.paths.open("x") as f:
            json.dump(raw, f, separators=(",", ":"))
    results["mix"] = [entry for group in results.values() for entry in group]
    groups = {}
    for name, records in results.items():
        keys = MIX if name == "mix" else (name,)
        rows = [r for key in keys for r in trial["groups"][key]["rows"][policy]]
        table = stats(records)
        hypotheses = profile([coverage[k] for k in keys])
        if (
            sum(hypotheses["miss_rank"].values())
            != table["reasons"]["absent_at_256"] + table["reasons"]["recovered_at_256"]
        ):
            raise ValueError("Not all missed edges were accounted for")
        groups[name] = {**table, "coverage": hypotheses, "budget": price(table, rows)}
        edges = [path for k in keys for path in coverage[k].edges]
        groups[name]["one_more_edge"] = recovery.price(rows, edges)
        if args.widths:
            lengths = [len(r["prompt"]) for key in keys for r in inputs[key]]
            samples = json.loads(args.widths.read_bytes())["samples"]
            groups[name]["estimated_width_costs"] = model(samples, records, rows, lengths)
    return {
        **(
            {"widths_sha": hashlib.sha256(args.widths.read_bytes()).hexdigest()}
            if args.widths
            else {}
        ),
        "policy": policy,
        "trial_sha": hashlib.sha256(blob).hexdigest(),
        "groups": groups,
    }


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument(
        "--policy",
        choices=[
            name
            for name, cfg in POLICIES.items()
            if cfg["target_nvfp4"] and cfg["draft_nvfp4"] and "tree_prices" not in cfg
        ],
        default="both4",
    )
    cli.add_argument("trial", type=Path)
    cli.add_argument("--paths", type=Path, help="Save per-prefix slot indices for joint replay")
    cli.add_argument("--widths", type=Path, help="Optional output from diagnostics.widths")
    args = cli.parse_args()
    args.out.write_text(json.dumps(audit(args), indent=2) + "\n")

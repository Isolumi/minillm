"""Replay every measured pass with a few CUDA events inside the captured graphs."""

import hashlib
import json
import statistics
from itertools import pairwise
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import all_ids
from benchmarks.forktree.engine import REQUEST, lookup, prompt_index

from .benchmark import POLICIES, parser, prepare_engine, variant
from .engine import Engine

PHASES = ("propose", "verify", "draft_features", "commit", "end")


class Timed(Engine):
    """CUDA events measure the graph on the GPU. The wall timer stays separate."""

    def capture(self, **kwargs):
        self.events = {name: torch.cuda.Event(enable_timing=True, external=True) for name in PHASES}
        for event in self.events.values():
            event.record()
        super().capture(**kwargs)

    def _draft(self):
        self.events["propose"].record()
        super()._draft()

    def _verify(self):
        self.events["verify"].record()
        super()._verify()
        self.events["end"].record()

    def _features(self, hidden, pos, rot, *, prefill=False):
        measure = not prefill and self.context_stream is None
        if measure:
            self.events["draft_features"].record()
        super()._features(hidden, pos, rot, prefill=prefill)
        if measure:
            self.events["commit"].record()

    def _finish_context(self, hidden, positions):
        # In a forked graph the scoring stream already paid for overlap.
        # Charge only the wait after the winner is known to draft_features.
        if self.context_stream is None:
            return super()._finish_context(hidden, positions)
        self.events["draft_features"].record()
        super()._finish_context(hidden, positions)
        self.events["commit"].record()

    def durations(self, copied):
        # The host can substitute a prompt copy without launching the draft graph.
        result = {
            a: 0.0 if copied and a == "propose" else self.events[a].elapsed_time(self.events[b])
            for a, b in pairwise(PHASES)
        }
        if min(result.values()) < 0:
            raise ValueError("Invalid event order")
        return result


def analyze(p, prompt, row, limit):
    output = [p.prefill(prompt)]
    p.search.reset(prompt, output[0], limit)
    lookup_table = prompt_index(prompt)
    steps = []
    for n, copied in zip(row["block_lengths"], row["lookup_rounds"], strict=True):
        guesses = lookup(lookup_table, prompt, output)
        if copied != bool(guesses):
            raise ValueError("Changed prompt-copy decision")
        if copied:
            p._copy_plan(output[-1], guesses)
        else:
            p.draft_graph.replay()
        p.target_graph.replay()
        result = p.search.result.tolist()
        if result[0] != n:
            raise ValueError("Changed acceptance length")
        context = len(prompt) + len(output) - 1
        steps.append((context, n, copied, p.durations(copied)))
        output.extend(result[1 : n + 1])
    if output != all_ids(row):
        raise ValueError("Replay changed a verified token or stop ID")
    return steps


def summary(steps):
    means = {k: statistics.mean(ms[k] for _, _, _, ms in steps) for k in PHASES[:-1]}
    totals = [sum(ms[k] for k in PHASES[:-1]) for _, _, _, ms in steps]
    cuts = statistics.quantiles(totals, n=100, method="inclusive")
    return {
        "passes": len(steps),
        "copies": sum(c for _, _, c, _ in steps),
        "decisions_per_pass": statistics.mean(n for _, n, _, _ in steps),
        "mean_context": statistics.mean(c for c, _, _, _ in steps),
        "milliseconds": means,
        "gpu_ms": sum(means.values()),
        "gpu_ms_percentiles": {"p50": cuts[49], "p95": cuts[94], "p99": cuts[98]},
        "gpu_ms_per_decision": sum(totals) / sum(n for _, n, _, _ in steps),
        "verify_fraction": means["verify"] / sum(means.values()),
    }


def breakdown(steps):
    # Partition once by context and separately by realized progress. Copies
    # skip the proposal graph, so they get their own progress bucket.
    bounds = (0, 128, 256, 384, 512, 1153)
    by_progress = {
        f"{a}-{b - 1}": summary(group)
        for a, b in pairwise((1, 2, 5, 9, 17, 33))
        if (group := [s for s in steps if not s[2] and a <= s[1] < b])
    }
    if copies := [s for s in steps if s[2]]:
        by_progress["prompt_copy"] = summary(copies)
    if sum(record["passes"] for record in by_progress.values()) != len(steps):
        raise ValueError("Invalid number of decisions in a draft pass")
    return {
        "all": summary(steps),
        "by_progress": by_progress,
        "by_context": {
            f"{a}-{b - 1}": summary(group)
            for a, b in pairwise(bounds)
            if (group := [s for s in steps if a <= s[0] < b])
        },
    }


@torch.inference_mode()
def run(args):
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    if any(trial["policies"].get(k) != POLICIES[k] for k in args.policies):
        raise ValueError("Expected the timed policies")
    inputs = cases(args.fork, args.model, remaining=args.fresh)
    base, weights = prepare_engine(args, engine=Timed)
    results = {}
    try:
        for name in args.policies:
            p = variant(base, weights, name, args.pctree)
            p.generate(REQUEST["ids"], 128)
            stats, combined = {}, []
            for g in ("fresh_instructions", "fresh_math") if args.fresh else MIX:
                batch = trial["groups"][g]
                if batch["input_sha"] != digest(inputs[g]):
                    raise ValueError("Changed replay prompts")
                steps = []
                for case, row in zip(inputs[g], batch["rows"][name], strict=True):
                    if case["index"] != row["index"]:
                        raise ValueError("Changed replay order")
                    steps.extend(analyze(p, case["prompt"], row, batch["limit"]))
                combined.extend(steps)
                stats[g] = summary(steps)
                print(name, g, stats[g], flush=True)
            results[name] = {**stats, **breakdown(combined)}
            del p
    finally:
        base.close()
    out = {
        "cohort": "fresh" if args.fresh else "primary",
        "trial_sha": hashlib.sha256(raw).hexdigest(),
        "policies": results,
    }
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("--fresh", action="store_true", help="Use only the two timed holdout groups")
    cli.add_argument("--policies", nargs="+", choices=tuple(POLICIES), default=["compact", "both4"])
    run(cli.parse_args())

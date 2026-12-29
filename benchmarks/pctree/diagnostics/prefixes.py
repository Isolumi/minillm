"""Compare two draft trees at identical prefixes. Only the DFlash tree is committed."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import WORK as FORK_WORK
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.branches import count_matches
from benchmarks.forktree.engine import Prototype
from benchmarks.forktree.native import counts
from benchmarks.forktree.prepare import prepare as prepare_control
from benchmarks.forktree.prepare import verify_target
from benchmarks.pctree.benchmark import SETTINGS, capture
from benchmarks.pctree.markov import DEPTH, install
from benchmarks.pctree.prepare import WORK, prepare
from minillm.tokenizer import DEFAULT_MODEL


class Record:
    """Save proposed trees for offline scoring. Time draft graph replays separately."""

    def __init__(self, p):
        self.p = p
        self.draft = p.draft_graph
        self.verify = p.target_graph
        p.draft_graph = self

    def replay(self):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        self.draft.replay()
        b.record()
        self.elapsed.append((a, b))

    def before_verify(self):
        self.nodes.append((self.p.tree.clone(), self.p.search.parents.clone()))
        if self.control is not None:
            # Preserve all 32 slots, even rejected siblings. They participate in
            # the draft feature projection's per-tensor activation quantization.
            tree, parents = self.control[len(self.nodes) - 1]
            self.p.tree.copy_(tree)
            self.p.search.parents.copy_(parents)
        self.verify.replay()

    def generate(self, prompt, limit, control=None):
        self.control = control
        self.nodes, self.elapsed = [], []
        self.p.target_graph = SimpleNamespace(replay=self.before_verify)
        try:
            output, meta = self.p.generate(prompt, limit)
        finally:
            self.p.target_graph = self.verify
        assert len(self.nodes) == len(meta["block_lengths"])
        assert len(self.elapsed) == len(self.nodes) - sum(meta["lookup_rounds"])
        total = sum(a.elapsed_time(b) for a, b in self.elapsed)
        return output, meta, total

    def rows(self):
        return [(t[0].tolist(), p.tolist()) for t, p in self.nodes]


def analyze(output, meta, before, after):
    total = Counter()
    pos = 1
    for n, copy, (a, ap), (b, bp) in zip(
        meta["block_lengths"], meta["lookup_rounds"], before, after, strict=True
    ):
        if copy:
            total["excluded_copies"] += 1
        else:
            assert a[0] == b[0] == output[pos - 1]
            # The final token is a target decision, even at the length cap.
            suffix = output[pos : min(pos + DEPTH, len(output) - 1)]
            old, new = count_matches(suffix, a, ap), count_matches(suffix, b, bp)
            assert old + 1 == n
            total["passes"] += 1
            total["longer" if new > old else "shorter" if new < old else "equal"] += 1
            total["control_accepted"] += old
            total["candidate_accepted"] += new
            for name, k in [("control", old), ("candidate", new)]:
                for depth in (1, 4, 8, 12, 15):
                    total[f"{name}_at_least_{depth}"] += int(k >= depth)
        pos += n
    assert pos == len(output)
    return total


@torch.inference_mode()
def audit(args):
    source = args.trial.read_bytes()
    trial = json.loads(source)
    for name in ("hybrid", args.candidate):
        assert trial["policies"][name] == SETTINGS[name]
    prepare_control(args.fork, offline=True)
    path = prepare(args.work, offline=True)
    verify_target(args.model)
    inputs = cases(args.fork, args.model)
    base = Prototype(args.fork, args.model)
    groups = {}
    try:
        dspark, weights = install(base, path)
        tables = counts(base.products.lib, args.fork, args.model)
        a, b = (
            Record(capture(base, dspark, weights, name, tables, args.work))
            for name in ("hybrid", args.candidate)
        )
        mapping = getattr(b.p.search, "mapping", None)
        allowed = set(mapping.tolist()) if mapping is not None else None
        for g in MIX:
            batch = trial["groups"][g]
            assert batch["input_sha"] == digest(inputs[g])
            total = Counter()
            for case, ref in zip(inputs[g], batch["rows"]["hybrid"], strict=True):
                out, meta, time_a = a.generate(case["prompt"], batch["limit"])
                other, forced, time_b = b.generate(case["prompt"], batch["limit"], a.nodes)
                assert ref["index"] == case["index"]
                assert (
                    out
                    == other
                    == ref["output_ids"]
                    + ([] if ref["terminal_id"] is None else [ref["terminal_id"]])
                )
                for field in ("block_lengths", "lookup_rounds"):
                    assert meta[field] == forced[field] == ref[field]
                total.update(analyze(out, meta, a.rows(), b.rows()))
                # Prefill chooses the first ID. The final ID always comes from
                # the target, even when the reply hits the length limit.
                if allowed is not None:
                    total["interior_tokens"] += len(out[1:-1])
                    total["in_draft_vocabulary"] += sum(t in allowed for t in out[1:-1])
                total["control_draft_ms"] += time_a
                total["candidate_draft_ms"] += time_b
            print(g, total)
            groups[g] = total
    finally:
        base.close()
    groups["mixed"] = sum(groups.values(), Counter())
    return {
        "trial_sha256": hashlib.sha256(source).hexdigest(),
        "candidate": args.candidate,
        "groups": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fork", type=Path, default=FORK_WORK)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--candidate", choices=("pctree", "parallel", "wide", "compact"), default="compact"
    )
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(audit(args), indent=2) + "\n")

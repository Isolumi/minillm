"""Untimed audit of both searches from the same prefixes on the GPU control's path."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX, POLICIES
from benchmarks.forktree.data import WORK, cases, digest
from benchmarks.forktree.engine import Linear, Prototype
from benchmarks.forktree.native import Search, counts
from benchmarks.forktree.prepare import prepare, verify_target
from minillm.tokenizer import DEFAULT_MODEL


class PairedHead(Linear):
    """Use one set of DFlash logits to construct two trees inside the same graph."""

    def __init__(self, engine, tables):
        h = engine.dhead
        super().__init__(h.weight, h.scale, h.activation)
        self.root = engine.buf
        self.other = Search(
            engine.products.lib, tables, on=POLICIES["fork"]["on"], off=POLICIES["fork"]["off"]
        )
        self.alternative = torch.empty_like(engine.tree)
        self.top = torch.empty(15, device="cuda", dtype=torch.long)

    def draft(self, x):
        scores = super().draft(x)
        logits = scores[0, 1:]
        self.other.plan(self.root, logits, self.alternative)
        self.top.copy_(logits.topk(32).indices[:, 0])
        return scores


class RecordingGraph:
    """Observe speculative passes. The ordinary verifier only sees the control."""

    def __init__(self, engine):
        self.graph = engine.draft_graph
        head = engine.dhead
        self.views = (
            head.top,
            engine.tree[0],
            engine.search.parents,
            head.alternative[0],
            head.other.parents,
        )
        self.trace = []

    def replay(self):
        self.graph.replay()
        self.trace.append([v.tolist() for v in self.views])


def count_matches(suffix, tokens, parents):
    children = {(p, t): i for i, (t, p) in enumerate(zip(tokens, parents, strict=True))}
    assert len(children) == len(tokens)
    node = 0
    for i, token in enumerate(suffix):
        node = children.get((node, token))
        if node is None:
            return i
    return len(suffix)


def attribute(output, meta, records):
    """Use the true continuation only *after* both sets of proposals have been recorded."""
    result = Counter()
    trace = iter(records)
    pos = 1
    for length, copy in zip(meta["block_lengths"], meta["lookup_rounds"], strict=True):
        if copy:
            result["excluded_copy_passes"] += 1
        else:
            top, before, bp, after, ap = next(trace)
            assert output[pos - 1] == before[0] == after[0]
            # The last decision is compulsory, either a stop or the last allowed token.
            suffix = output[pos : min(pos + len(top), len(output) - 1)]
            divergence = next((j for j, t in enumerate(suffix) if top[j] != t), len(suffix))
            old = count_matches(suffix, before, bp)
            new = count_matches(suffix, after, ap)
            assert old + 1 == length
            result["passes"] += 1
            result["more" if new > old else "fewer" if new < old else "equal"] += 1
            for name, n in (("tail", old), ("fork", new)):
                result[name + "_before"] += min(divergence, n)
                result[name + "_at"] += int(n > divergence)
                result[name + "_after"] += max(0, n - divergence - 1)
        pos += length
    assert pos == len(output) and next(trace, None) is None
    return result


@torch.inference_mode()
def audit(args):
    source = args.trial.read_bytes()
    trial = json.loads(source)
    assert all(trial["policies"][k] == POLICIES[k] for k in ("tail", "fork"))
    prepare(args.work, offline=True)
    verify_target(args.model)
    inputs = cases(args.work, args.model)
    engine = Prototype(args.work, args.model)
    checks = {}
    try:
        tables = counts(engine.products.lib, args.work, args.model)
        engine.dhead = PairedHead(engine, tables)
        engine.capture(tables=tables, ordered=True, on=0.0, off=0.0)
        engine.draft_graph = recorder = RecordingGraph(engine)
        for g in MIX:
            batch = trial["groups"][g]
            assert batch["input_sha"] == digest(inputs[g])
            total = Counter()
            for case, ref, other in zip(
                inputs[g], batch["rows"]["tail"], batch["rows"]["fork"], strict=True
            ):
                recorder.trace.clear()
                output, meta = engine.generate(case["prompt"], batch["limit"])
                for row in (ref, other):
                    assert row["index"] == case["index"]
                    assert output == row["output_ids"] + (
                        [] if row["terminal_id"] is None else [row["terminal_id"]]
                    )
                assert meta["block_lengths"] == ref["block_lengths"]
                assert meta["lookup_rounds"] == ref["lookup_rounds"]
                total.update(attribute(output, meta, recorder.trace))
            print(g, dict(total))
            checks[g] = total
    finally:
        engine.close()
    checks["mixed"] = sum(checks.values(), Counter())
    return {"trial_sha256": hashlib.sha256(source).hexdigest(), "groups": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(audit(args), indent=2) + "\n")

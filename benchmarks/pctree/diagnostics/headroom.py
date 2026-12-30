"""Replay a wider tree at every prefix while holding committed draft features fixed.

This estimates the benefit of extra verifier slots if they cost nothing. Timing a
real verifier is a separate experiment. A different pass boundary can also change
the FP8 scales used to produce future draft features.
"""

import argparse
import ctypes as C
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import WORK as FORK_WORK
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import all_ids
from benchmarks.forktree.engine import Prototype, lookup, prompt_index
from benchmarks.forktree.native import WIDTH, check, pointers
from benchmarks.forktree.prepare import prepare as prepare_control
from benchmarks.forktree.prepare import verify_target
from benchmarks.pctree.benchmark import SETTINGS
from benchmarks.pctree.markov import DEPTH, install
from benchmarks.pctree.parallel import SHORTLIST, ParallelSearch, library, project
from benchmarks.pctree.prepare import WORK, prepare
from minillm.tokenizer import DEFAULT_MODEL

BUDGETS = (32, 48, 64, 96, 128, 256)


class Probe(ParallelSearch):
    def instrument(self, work, shortlist=SHORTLIST, *, depth=DEPTH, name="extend.so"):
        self.extension = C.CDLL(str((work / name).resolve()))
        # extend.cu links the same setup() as the corresponding planner.
        # Check the compiled width before handing it either scratch buffer.
        check(self.extension.setup(WIDTH, depth, shortlist))
        self.extension.wider.argtypes = [C.c_void_p] * 7
        self.trace = torch.empty((256, 4), device="cuda", dtype=torch.int32)
        self.edges = torch.empty((256, shortlist), device="cuda")
        self.allowed = set(self.mapping.tolist())

    def candidates(self, root, logits):
        data = super().candidates(root, logits)
        self.ids, self.values = data[1:3]
        check(self.extension.wider(*pointers(*data, self.trace, self.edges)))
        return data


def replay(trace, width):
    """Match a connected path, then add the mandatory target decision."""
    i = passes = 0
    while i < len(trace):
        path, copy = trace[i]
        i += copy or (1 + sum(slot < width for slot in path))
        passes += 1
    assert i == len(trace)
    return passes


def analyze(engine, prompt, row, limit, *, observe=None):
    output, meta = engine.generate(prompt, limit)
    assert output == all_ids(row)
    for k in ("block_lengths", "lookup_rounds"):
        assert meta[k] == row[k]
    n = len(output) - 1
    if n == 0:
        return [], Counter()
    start = len(prompt)
    # Generate first. Replay these exact draft cache vectors one at a time.
    # The current root is known. No future token or KV is visible to the drafter.
    draft = engine.cache[-2 * len(engine.dlayers) :]
    saved = draft[:, start : start + n].clone()
    draft[:, start:].zero_()
    search = engine.search
    depth = search.ids.shape[0]
    seq = torch.tensor(output + [0] * (depth + 1), device="cuda")
    order = torch.arange(WIDTH, device="cuda")
    trees = torch.empty((n, *search.trace.shape), device="cuda", dtype=torch.int32)
    ids = torch.empty((n, depth, search.edges.size(1)), device="cuda", dtype=torch.long)
    values = torch.empty_like(ids, dtype=torch.bfloat16)
    # Some drafters condition the pairwise scores on the current hidden state.
    # Store those queries alongside the live lists, before decoding the suffix.
    query = getattr(search, "edge_query", None)
    queries = query.new_empty((n, *query.shape)) if query is not None else None
    if queries is not None and observe is None:
        raise ValueError("A conditional bridge needs a rank observer")
    parents = torch.empty((n, WIDTH), device="cuda", dtype=torch.int32)
    selected = torch.empty((n, WIDTH), device="cuda", dtype=torch.long)
    for i in range(n):
        if i:
            draft[:, start + i - 1].copy_(saved[:, i - 1])
        engine.pos.copy_(order + (start + i))
        engine.lengths[1:].fill_(start + i + WIDTH)
        engine.buf[0, :1].copy_(seq[i : i + 1])
        engine.draft_graph.replay()
        trees[i].copy_(search.trace)
        parents[i].copy_(search.parents)
        selected[i].copy_(engine.tree[0])
        ids[i].copy_(search.ids)
        values[i].copy_(search.values)
        if queries is not None:
            queries[i].copy_(query)
    assert torch.equal(trees[:, :WIDTH, 0].long(), selected)
    assert torch.equal(trees[:, :WIDTH, 2], parents)

    # Only now look at the suffix, for offline scoring.
    table = prompt_index(prompt)
    trace = []
    for i, nodes in enumerate(trees.tolist()):
        suffix = output[i + 1 : min(i + depth + 1, n)]
        path = []
        parent = 0
        for slot, (tok, _, p, _) in enumerate(nodes[1:], 1):
            if p == parent and len(path) < len(suffix) and tok == suffix[len(path)]:
                path.append(slot)
                parent = slot
        copy = 0
        guesses = lookup(table, prompt, output[: i + 1])
        if guesses:
            copy = 1
            for token, expected in zip(guesses, output[i + 1 : n]):
                if token != expected:
                    break
                copy += 1
        trace.append((path, copy))

    ranks = None
    if observe is not None:
        ranks = observe(trace, row, seq, ids, values, search.weights, queries=queries)

    # Classify the edge at which ordinary 32-slot passes ended. A token at
    # the limit must be credited to the verifier even if the draft had it.
    reasons = Counter()
    i = 0
    for count, copied in zip(row["block_lengths"], row["lookup_rounds"], strict=True):
        path, copy = trace[i]
        assert copied == bool(copy)
        assert count == (copy or 1 + sum(t < WIDTH for t in path))
        if copy:
            reasons["copy"] += 1
        elif i + count == n:
            reasons["stop_or_limit"] += 1
        elif count == depth + 1:
            reasons["full_depth"] += 1
        else:
            reasons["recovered_at_256" if len(path) >= count else "absent_at_256"] += 1
            token = output[i + count]
            proposed = ids[i, count - 1]
            if token not in search.allowed:
                reasons["outside_projection"] += 1
            elif not (proposed == token).any():
                reasons["outside_shortlist"] += 1
            elif ranks is not None:
                rank = ranks[i][count - 1]
                assert rank > 0
                reasons["conditional_first" if rank == 1 else "conditional_lower"] += 1
            else:
                left, right = search.weights
                prev = output[i + count - 1]
                logits = values[i, count - 1].float() + (right[proposed] @ left[prev]).float()
                rank = int((logits > logits[proposed == token]).sum())
                reasons["conditional_first" if rank == 0 else "conditional_lower"] += 1
        i += count
    assert i == n and replay(trace, WIDTH) == len(row["block_lengths"])
    return trace, reasons


def summarize(entries):
    total = sum(len(t) for t, _ in entries)
    passes = {k: sum(replay(t, k) for t, _ in entries) for k in BUDGETS}
    return {
        "decisions": total,
        "passes": passes,
        "decisions_per_pass": {k: total / p for k, p in passes.items()},
        "reasons": sum((r for _, r in entries), Counter()),
    }


@torch.inference_mode()
def audit(args):
    data = args.trial.read_bytes()
    rows = json.loads(data)
    cfg = SETTINGS["compact"]
    assert (
        rows["policies"]["compact"] == cfg and cfg["branches"] == 31 and cfg["temperature"] == 1.4
    )
    prepare_control(args.fork, offline=True)
    path = prepare(args.work, offline=True)
    verify_target(args.model)
    inputs = cases(args.fork, args.model)
    base = Prototype(args.fork, args.model)
    results = {}
    try:
        engine, w = install(base, path)
        mapping = project(engine, w[0], cfg["rows"])
        probe = Probe(
            engine.products.lib, library(args.work), w, mapping, branches=31, temperature=1.4
        )
        probe.instrument(args.work)
        engine.capture(search=probe, ordered=True, fast_context=True)
        for g in MIX:
            batch = rows["groups"][g]
            assert batch["input_sha"] == digest(inputs[g])
            results[g] = []
            for case, row in zip(inputs[g], batch["rows"]["compact"], strict=True):
                assert case["index"] == row["index"]
                results[g].append(analyze(engine, case["prompt"], row, batch["limit"]))
            print(g, summarize(results[g]), flush=True)
    finally:
        base.close()
    results["mix"] = [entry for group in results.values() for entry in group]
    return {
        "trial_sha": hashlib.sha256(data).hexdigest(),
        "groups": {k: summarize(v) for k, v in results.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fork", type=Path, default=FORK_WORK)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args), indent=2) + "\n")

"""Check every decision against the archived FP8 target with contiguous causal KV rows.

This is teacher forcing on already generated outputs. No draft, tree planning or
benchmark timing. The candidate at position t can only see input through t-1.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from minillm.tokenizer import DEFAULT_MODEL

from ..data import WORK, cases, digest
from ..engine import Prototype
from ..native import WIDTH
from ..prepare import prepare, verify_target


def predictions(engine, prompt, ids):
    """Score all continuations, even after a mismatch. No output expansion or sampling."""
    result = [engine.prefill(prompt)]
    for start in range(0, len(ids) - 1, WIDTH):
        n = min(len(ids) - 1 - start, WIDTH)
        # The linear layout is the same as the prompt-copy path. Every occupied
        # query sees the prompt and contiguous rows up through its own slot.
        engine._copy_plan(ids[start], ids[start + 1 : start + n])
        engine.target_graph.replay()
        result.extend(engine.choices[:n].tolist())
        engine.pos.add_(n)
        engine.lengths[1:].add_(n)
    return result


def all_ids(row):
    return row["output_ids"] + ([] if row["terminal_id"] is None else [row["terminal_id"]])


def check_trial(engine, inputs, path):
    data = path.read_bytes()
    raw = json.loads(data)
    metrics = {}
    for name, batch in raw["groups"].items():
        assert batch["input_sha"] == digest(inputs[name])
        counts = {k: Counter() for k in ("original", "hybrid")}
        for i, case in enumerate(inputs[name]):
            checked = {}
            for policy, counter in counts.items():
                row = batch["rows"][policy][i]
                assert row["index"] == case["index"]
                ids = all_ids(row)
                if policy == "hybrid":
                    assert ids == all_ids(batch["rows"]["ordered"][i])
                key = tuple(ids)
                if key not in checked:
                    got = predictions(engine, case["prompt"], ids)
                    checked[key] = sum(t != p for t, p in zip(ids, got, strict=True))
                errors = checked[key]
                counter.update(
                    requests=1,
                    exact_replies=int(errors == 0),
                    decisions=len(ids),
                    mismatches=errors,
                )
        print(name, counts, flush=True)
        metrics[name] = counts
    return {"sha256": hashlib.sha256(data).hexdigest(), "groups": metrics}


@torch.inference_mode()
def audit(args):
    prepare(args.work, offline=True)
    verify_target(args.model)
    inputs = cases(args.work, args.model, remaining=True)
    engine = Prototype(args.work, args.model)
    try:
        # The original masked attention kernel, with no special branch gather.
        engine.capture(ordered=False)
        return {p.name: check_trial(engine, inputs, p) for p in args.trials}
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(audit(args), indent=2) + "\n")

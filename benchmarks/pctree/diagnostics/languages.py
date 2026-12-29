"""Check how vocabulary pruning behaves on synthetic requests in eight languages."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import REQUEST, request
from benchmarks.forktree.data import WORK as FORK_WORK
from benchmarks.forktree.engine import Prototype
from benchmarks.forktree.native import counts
from benchmarks.forktree.prepare import prepare as prepare_control
from benchmarks.forktree.prepare import verify_target
from benchmarks.pctree.benchmark import capture
from benchmarks.pctree.markov import install
from benchmarks.pctree.prepare import WORK, prepare
from minillm.tokenizer import DEFAULT_MODEL, encode, tokenizer

LANGUAGES = (
    "English",
    "Spanish",
    "Mandarin Chinese, in simplified characters",
    "Japanese",
    "Korean",
    "Russian",
    "Arabic",
    "Hindi",
)
QUESTIONS = (
    "Tell a short story about a clockmaker who lives on a boat.",
    "Suggest some plausible names for imaginary bookstores, explaining why each name suits the shop.",
    "Explain how birds use air currents to fly long distances to a curious child.",
    "Write a dialogue between two musicians preparing for their first concert.",
)
POLICIES = ("hybrid", "wide", "compact")
LIMIT = 128


def measure(rows, mapping):
    """Compare the same output and count potential draft IDs absent from compact."""
    control = rows["hybrid"]
    ids = control["output_ids"]
    stop = control["terminal_id"]
    interior = ids[1:] if stop is not None else ids[1:-1]
    out = Counter(
        interior_tokens=len(interior), outside_projection=sum(t not in mapping for t in interior)
    )
    for name, r in rows.items():
        if ids != r["output_ids"] or stop != r["terminal_id"]:
            raise ValueError(f"{name} disagreed with the verified reply")
        out[f"{name}_passes"] = len(r["block_lengths"])
    out["decisions"] = sum(control["block_lengths"])
    out["matched_requests"] = 1
    return out


@torch.inference_mode()
def probe(fork, work, model):
    prepare_control(fork, offline=True)
    path = prepare(work, offline=True)
    verify_target(model)
    tok = tokenizer(model)
    base = Prototype(fork, model)
    try:
        dspark, weights = install(base, path)
        tables = counts(base.products.lib, fork, model)
        policies = {k: capture(base, dspark, weights, k, tables, work) for k in POLICIES}
        mapping = set(policies["compact"].search.mapping.tolist())
        for p in policies.values():
            p.generate(REQUEST["ids"], LIMIT)
        totals = {lang: Counter() for lang in LANGUAGES}
        i = 0
        for q in QUESTIONS:
            for lang in LANGUAGES:
                prompt = encode(tok, f"Write your entire answer in {lang}. {q}")
                order = POLICIES[i:] + POLICIES[:i]
                rows = {k: request(policies[k].generate, prompt, LIMIT) for k in order}
                totals[lang].update(measure(rows, mapping))
                i = (i + 1) % len(POLICIES)
        return {
            "limit": LIMIT,
            "requests_per_language": len(QUESTIONS),
            "by_requested_language": totals,
        }
    finally:
        base.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fork", type=Path, default=FORK_WORK)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    output = probe(args.fork, args.work, args.model)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    for lang, stats in output["by_requested_language"].items():
        print(
            lang,
            stats["outside_projection"],
            stats["interior_tokens"],
            *(stats[k + "_passes"] for k in POLICIES),
        )

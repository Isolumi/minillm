"""Price an idealized second verifier on exact FP16 reference paths.

The draft and pass boundaries come from the forced replay. A separate causal
replay scores the real shortlist winners on those prefixes. Neither pass runs
inside the timed benchmark. An oracle can repair a whole pass at once.
"""

import gc
import json
import math
from pathlib import Path

import torch

from benchmarks.forktree.native import WIDTH

from ..benchmark import POLICIES, configure, prepare_engine, spine_parser, variant
from ..comparison.protocol import STOPS
from ..forced import Replay
from .confidence import Scores
from .precision import continuation, inputs

THRESHOLDS = (0.125, 0.25, 0.5, 1, 2, 4, 8)


def schedule(args, groups):
    base, weights = prepare_engine(args, engine=Replay)
    try:
        p = variant(base, weights, args.policy, args.pctree)
        for rows in groups.values():
            for prompt, ids, trace in rows:
                stop = ids[-1] in STOPS
                saved = {
                    "output_ids": ids[:-1] if stop else ids,
                    "terminal_id": ids[-1] if stop else None,
                }
                row = p.replay({"prompt": prompt}, saved, 512)
                trace["steps"] = row["block_lengths"]
    finally:
        base.close()


def replay(args, groups):
    p, _ = prepare_engine(args, engine=Scores, draft=False)
    try:
        configure(p, args.policy, draft=False)
        p.capture(ordered=False, fast_context=True)
        for rows in groups.values():
            for prompt, ids, trace in rows:
                margins = []
                actual = continuation(p, ids, p.prefill(prompt), margins=margins)
                trace.update(
                    first=actual[0] != ids[0],
                    errors=[a != b for a, b in zip(actual[1:], ids[1:], strict=True)],
                    margins=margins,
                )
    finally:
        p.close()


def passes(trace):
    """Align the score gaps to actual draft decisions, including the stop."""
    steps, errors, margins = (trace[k] for k in ("steps", "errors", "margins"))
    if (
        sum(steps) != len(errors)
        or len(errors) != len(margins)
        or any(not 1 <= n <= WIDTH for n in steps)
        or not all(map(math.isfinite, margins))
    ):
        raise ValueError("Invalid reference replay")
    i = 0
    for n in steps:
        yield sum(errors[i : i + n]), min(margins[i : i + n])
        i += n


def compare(traces):
    rows = [list(passes(t)) for t in traces]
    blocks = [b for row in rows for b in row]
    wrong = sum(n > 0 for n, _ in blocks)
    out = {
        "requests": len(rows),
        "passes": len(blocks),
        "decisions": sum(len(t["errors"]) for t in traces),
        "first_mismatches": sum(t["first"] for t in traces),
        "decode_mismatches": sum(n for n, _ in blocks),
        "mismatched_passes": wrong,
        "exact": sum(not t["first"] and not any(t["errors"]) for t in traces),
        "gates": {},
    }
    for threshold in THRESHOLDS:
        chosen = [n for n, margin in blocks if margin < threshold]
        # Correct every flagged pass and assume a free, correct first token.
        # A reply is only recoverable this way if all *other* decisions match.
        rescued = sum(not any(n and m >= threshold for n, m in row) for row in rows)
        out["gates"][str(threshold)] = {
            "passes": len(chosen),
            "clean_passes": chosen.count(0),
            "flagged_errors": sum(chosen),
            "exact_with_free_first": rescued,
        }
    return out


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local or not POLICIES[args.policy].get("output_rank"):
        raise ValueError("Use a calibrated shortlist policy and a new path")
    sha, groups = inputs(args)
    args.policies = [args.policy]
    schedule(args, groups)
    gc.collect()
    torch.cuda.empty_cache()
    replay(args, groups)
    data = {k: [t for _, _, t in rows] for k, rows in groups.items()}
    data["total"] = [t for group in data.values() for t in group]
    result = {
        "scope": (
            "Forced FP16 prefixes. Flag the pass if any committed decision has a dense "
            "logit margin below the threshold. Assume a correct first token and perfect "
            "correction. This uses future information and never changes the timed replies."
        ),
        "policy": args.policy,
        "reference_sha": sha,
        "groups": {k: compare(v) for k, v in data.items()},
    }
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)

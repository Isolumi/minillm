"""Measure one chat prompt on the 5090 using the same timer as the benchmark."""

import json

import torch

from benchmarks.forktree.benchmark import request
from benchmarks.forktree.native import CONTEXT
from minillm.tokenizer import encode, tokenizer

from .benchmark import POLICIES, parser, prepare_engine, variant


def validate(prompt, limit, repeats):
    if not prompt or limit < 1 or len(prompt) + limit > CONTEXT or repeats < 1:
        raise ValueError(
            f"Use positive repeats and fit the formatted prompt and reply in {CONTEXT} tokens"
        )


def compare(runners, prompt, limit, repeats):
    order = list(runners)
    trials = {name: [] for name in order}
    for run in runners.values():
        run(prompt, min(32, limit))
    for i in range(repeats):
        at = i % len(order)
        for name in order[at:] + order[:at]:
            trials[name].append(request(runners[name], prompt, limit))
    return trials


def summary(rows, reference, tok):
    first = rows[0]
    for key in ("output_ids", "terminal_id", "block_lengths", "lookup_rounds"):
        if any(r[key] != first[key] for r in rows):
            raise ValueError("Output or pass boundaries changed between repeats")
    visible = len(first["output_ids"])
    passes = len(first["block_lengths"])
    decisions = sum(first["block_lengths"])
    total = sum(r["total_ms"] for r in rows) / len(rows)
    ttft = sum(r["ttft_ms"] for r in rows) / len(rows)
    return {
        "reply": tok.decode(first["output_ids"], skip_special_tokens=False),
        "visible_tokens": visible,
        "terminal_id": first["terminal_id"],
        "matches_first_policy": all(
            first[k] == reference[k] for k in ("output_ids", "terminal_id")
        ),
        "total_ms": total,
        "ttft_ms": ttft,
        "tokens_per_second": 1000 * visible / total,
        "passes": passes,
        "prompt_copy_passes": sum(first["lookup_rounds"]),
        "ms_per_pass": (total - ttft) / passes if passes else None,
        "accepted_per_pass": (decisions - passes) / passes if passes else None,
    }


@torch.inference_mode()
def measure(args):
    tok = tokenizer(args.model)
    prompt = encode(tok, args.prompt)
    validate(prompt, args.limit, args.repeats)
    if len(set(args.policies)) != len(args.policies):
        raise ValueError("Duplicate policy")
    base, weights = prepare_engine(args)
    try:
        runners = {
            k: variant(base, weights, k, args.pctree).generate for k in args.policies
        }
        trials = compare(runners, prompt, args.limit, args.repeats)
        reference = trials[args.policies[0]][0]
        return {
            "prompt_tokens": len(prompt),
            "limit": args.limit,
            "repeats": args.repeats,
            "policies": {k: summary(v, reference, tok) for k, v in trials.items()},
        }
    finally:
        base.close()


if __name__ == "__main__":
    cli = parser(__doc__, output=False)
    cli.set_defaults(local=False)
    cli.add_argument("--policies", nargs="+", choices=tuple(POLICIES), default=["qkv4"])
    cli.add_argument("--prompt", required=True)
    cli.add_argument("--limit", type=int, default=128)
    cli.add_argument("--repeats", type=int, default=4)
    options = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(measure(options), indent=2, ensure_ascii=False))

"""Independent first-turn speed check on the public, in-context part of SPEED-Bench."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.native import CONTEXT
from benchmarks.forktree.prepare import verify_target
from minillm.runner import Runner
from minillm.tokenizer import encode, tokenizer

from ..benchmark import MODES, parser, run
from . import paired
from .protocol import collect

DATASET = "nvidia/SPEED-Bench"
REVISION = "9a5e0b3efca111030a2c0fbaa05180d33f06d0d4"
SHA = "bb5ddc59123d0d3aebfb5bd70654dd6b56dde00a44b27153f408616073d08afb"
GROUP = "transfer"


def select(samples, tokenize, seen):
    used = set(seen)
    excluded = Counter()
    rows = []
    for i, item in enumerate(samples):
        text = item["turns"][0]
        if "FULL BENCHMARK DATA" in text:
            excluded["withheld"] += 1
            continue
        prompt = tokenize(text)
        key = tuple(prompt)
        if key in used:
            excluded["duplicate"] += 1
            continue
        if len(prompt) + 512 > CONTEXT:
            excluded["too_long"] += 1
            continue
        used.add(key)
        rows.append({"index": i, "prompt": prompt, "category": item["category"]})
    return rows, dict(excluded)


def prepare(args):
    import pyarrow.parquet as pq

    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Expected {DATASET} qualitative test parquet at {REVISION}")
    verify_target(args.model)
    seen = {
        tuple(x["prompt"]) for g in cases(args.fork, args.model, remaining=True).values() for x in g
    }
    tok = tokenizer(args.model)
    return select(pq.read_table(args.parquet).to_pylist(), lambda s: encode(tok, s), seen)


def summarize(rows, groups, name, rival):
    # The dataset is uneven after filtering. Bootstrap with the same category mix.
    def split(records):
        return [[records[i] for i in idx] for idx in groups]

    own, other = split(rows[name]), split(rows[rival])
    ref = [r for g in split(rows["reference"]) for r in g]
    outputs = {}
    for k, records in rows.items():
        current = [r for g in split(records) for r in g]
        outputs[k] = {**paired.timing(current), **paired.exact(current, ref)}
    contenders = {k: split(v) for k, v in rows.items() if k not in {name, "reference"}}
    return {
        "results": outputs,
        "fastest": paired.fastest(own, contenders),
        "comparison": paired.relative(own, other),
        "decode": paired.decode_budget(
            [r for group in own for r in group], 2 * outputs[rival]["tokens_s"]
        ),
    }


def entrants(args, inputs):
    """Grade all requested engines on precisely the same inputs, including short replies."""
    data, evidence = {}, {}
    sources = [
        (args.policy, args.local_runs),
        (args.against, args.external_runs),
        ("reference", args.fp16_runs),
        *((entry[0], entry[1:]) for entry in args.control),
    ]
    for key, files in sources:
        if key in data or not files:
            raise ValueError(f"Missing or duplicate input trials for {key}")
        data[key], evidence[key] = collect(key, files, inputs)
        if set(data[key]) != set(inputs):
            raise ValueError(f"Missing transfer group for {key}")
    return data, evidence


def report(args, samples, excluded):
    data, evidence = entrants(args, {GROUP: samples})
    rivals = {name: groups[GROUP] for name, groups in data.items()}
    split = {}
    for i, row in enumerate(samples):
        split.setdefault(row["category"], []).append(i)
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "sha256": SHA,
        "excluded": excluded,
        "input_sha": digest(samples),
        "protocol": "Unique, available first turns only, 512 output tokens. Speed and exact replies only.",
        "candidate": args.policy,
        "against": args.against,
        "overall": summarize(rivals, list(split.values()), args.policy, args.against),
        "categories": {
            k: summarize(rivals, [indices], args.policy, args.against)
            for k, indices in split.items()
        },
        "evidence": evidence,
    }


@torch.inference_mode()
def measure(args, inputs, suite):
    if args.policy == "reference":
        p = Runner.from_pretrained(args.model, capacity=CONTEXT, rmsnorm="triton")
        return evaluate(
            {"reference": lambda x, n: (p.generate(x, n), {})},
            suite,
            inputs,
            0,
            args.out,
            groups=tuple(inputs),
        )
    args.policies, args.suite, args.offset = [args.policy], suite, 0
    return run(args, inputs=inputs)


@torch.inference_mode()
def main(args):
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows, excluded = prepare(args)
    print(len(rows), excluded, Counter(r["category"] for r in rows))
    inputs = {GROUP: [{"index": r["index"], "prompt": r["prompt"]} for r in rows]}
    if args.mode == "run":
        return measure(args, inputs, GROUP)
    payload = inputs if args.mode == "export" else report(args, rows, excluded)
    with args.out.open("x") as file:
        json.dump(payload, file, indent=2 if args.mode == "report" else None, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("mode", choices=["run", "export", "report"])
    cli.add_argument("--parquet", type=Path, required=True)
    cli.add_argument("--policy", choices=[*MODES, "reference"])
    cli.add_argument("--against", default="v_ds_15_512_fp8")
    cli.add_argument("--local-runs", nargs="+", type=Path)
    cli.add_argument("--external-runs", nargs="+", type=Path)
    cli.add_argument("--fp16-runs", nargs="+", type=Path)
    cli.add_argument(
        "--control", action="append", nargs="+", default=[], help="Additional name and result paths"
    )
    options = cli.parse_args()
    if options.mode != "export" and not options.policy:
        cli.error("Specify --policy for measurements and comparisons")
    if options.mode == "report" and options.policy == "reference":
        cli.error("The comparison requires a candidate and a separate FP16 reference")
    main(options)

"""Separate long-prompt cost and tree decode on deterministic key lookup tasks.

This workload is independent of the short-context speed trial. Both limits
start from an empty logical cache, including on the second use of a prompt.
"""

import argparse
import hashlib
import json
import random
import re
from functools import partial
from pathlib import Path
from statistics import fmean

from . import rival

LIMITS = (1, 128)
BUDGETS = (512, 1024, 2048, 4096, 8192, 16384)
REPEATS = 8
REFERENCE = {"precision": "fp16", "model_revision": rival.REQUEST["revision"], "rmsnorm": "triton"}


def questions(tok, budget, size, n=REPEATS, *, start=0):
    from minillm.tokenizer import encode

    # Each fixed-width decimal row uses the same number of tokens in Qwen.
    # Within each replicate move a fixed set of keys across the prompt as it grows.
    out = []
    for i in range(start, start + n):
        rng = random.Random(5090 + 100 * size + i)
        keys = rng.sample(range(1000, 10000), 2048)
        codes = rng.sample(range(100000, 1000000), 2048)
        query = ", ".join(map(str, keys[:size]))

        def prompt(count, i=i, keys=keys, codes=codes, query=query):
            rows = list(range(size, count))
            order = list(range(size))
            # Spread the requested keys uniformly, then ask in a shuffled order.
            rng_order = random.Random(25090 + i)
            rng_order.shuffle(order)
            for j, key in enumerate(order):
                frac = (j + (i - start + 0.5) / n) / size
                rows.insert(round(frac * (count - 1)), key)
            table = "".join(f"{keys[k]} {codes[k]}\n" for k in rows)
            text = (
                "Each line gives an order number and its six-digit pickup code.\n"
                + table
                + f"\nFind the pickup codes for orders {query}. "
                "Return only the six-digit codes in the requested order, one per line."
            )
            return encode(tok, text)

        first = prompt(size)
        per = len(prompt(size + 1)) - len(first)
        count = size + (budget - len(first)) // per
        if not size <= count <= len(keys):
            raise ValueError("Unexpected tokenizer or budget")
        ids = prompt(count)
        if not budget - per < len(ids) <= budget:
            raise ValueError("Inconsistent decimal tokenization")
        out.append({"index": i, "prompt": ids, "answers": codes[:size]})
    return out


def inputs(model, longest):
    from minillm.tokenizer import tokenizer

    tok = tokenizer(model)
    return {f"{b}-{k}": questions(tok, b, k) for b in BUDGETS if b <= longest for k in (1, 12)}


def dataset(args):
    """Use different orders and codes for additional long, twelve-key probes."""
    count = getattr(args, "extra_queries", 0)
    if count == 0:
        return inputs(args.model, args.longest)
    if count < 1:
        raise ValueError("Expected a positive number of additional queries")
    from minillm.tokenizer import tokenizer

    rows = questions(tokenizer(args.model), args.longest, 12, count, start=REPEATS)
    return {f"{args.longest}-12": rows}


def measure(data, generate, policy, configuration, capacity):
    result = {"policy": policy, "configuration": configuration, "capacity": capacity, "groups": {}}
    # Warm both limits and every observed shape, without recording the results.
    for limit in LIMITS:
        generate(rival.REQUEST["ids"], limit)
    for rows in data.values():
        generate(rows[0]["prompt"], 1)
    for g, rows in data.items():
        seq = [(r["index"], r["prompt"]) for r in rows]
        sha = hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()
        runs = {str(n): [] for n in LIMITS}
        for i, row in enumerate(rows):
            for n in LIMITS[:: 1 if i % 2 == 0 else -1]:
                runs[str(n)].extend(rival.measure([row], n, generate))
        result["groups"][g] = {"input_sha": sha, "runs": runs}
        print(
            g,
            len(rows[0]["prompt"]),
            [round(fmean(r["total_ms"] for r in v), 3) for v in runs.values()],
            flush=True,
        )
    return result


def execute(args):
    capacity = args.longest + max(LIMITS)
    if args.mode == "rival":
        data = json.loads(args.data.read_bytes())
        if max(int(g.split("-")[0]) for g in data) != args.longest:
            raise ValueError("Length groups and requested context differ")
        generate, config, _ = rival.selected(args, limits=LIMITS, capacity=capacity)
        return measure(data, generate, rival.name_for(args), config, capacity)
    data = dataset(args)
    if args.mode == "stage":
        return {
            g: [{"index": r["index"], "prompt": r["prompt"]} for r in rows]
            for g, rows in data.items()
        }

    import torch

    from ..benchmark import POLICIES, Engine, prepare_engine, uses_spine, variant

    if args.policy == "reference":
        from benchmarks.forktree.prepare import verify_target
        from minillm.runner import Runner

        verify_target(args.model)
        with torch.inference_mode():
            runner = Runner.from_pretrained(args.model, capacity=capacity, rmsnorm="triton")
            return measure(
                data,
                lambda prompt, n: (runner.generate(prompt, n), {}),
                args.policy,
                REFERENCE,
                capacity,
            )
    if args.policy not in ("quick4", "compact") and (
        args.policy not in POLICIES or not uses_spine(args.policy)
    ):
        raise ValueError("Expected compact, quick4, reference or a DSpine policy")
    args.local = False
    args.policies = [args.policy]
    with torch.inference_mode():
        engine, weights = prepare_engine(args, engine=partial(Engine, capacity=capacity))
        try:
            p = variant(engine, weights, args.policy, args.pctree)
            return measure(data, p.generate, args.policy, POLICIES[args.policy], capacity)
        finally:
            engine.close()


def code_hits(tok, case, row):
    """Score the complete ordered list and individual requested positions."""
    numbers = list(map(int, re.findall(r"\d+", tok.decode(row["output_ids"]))))
    answers = case["answers"]
    return int(numbers == answers), sum(a == b for a, b in zip(numbers, answers))


def stats(tok, group, batch, data, capacity):
    from .protocol import sequence, validate

    for n in LIMITS:
        validate(
            dict(batch, limit=n), group, data, batch["runs"][str(n)], limit=n, capacity=capacity
        )
    first, full = (batch["runs"][str(n)] for n in LIMITS)
    correct = matched = total = 0
    for case, x, y in zip(data, first, full, strict=True):
        if sequence(x)[0] != sequence(y)[0]:
            raise ValueError("Changing the limit changed the first token")
        exact, positions = code_hits(tok, case, y)
        correct += exact
        matched += positions
        total += len(case["answers"])
    first_ms = fmean(r["total_ms"] for r in first)
    full_ms = fmean(r["total_ms"] for r in full)
    result = {
        "mean_cap1_ms": first_ms,
        "mean_cap128_ms": full_ms,
        "mean_visible_tokens": fmean(len(r["output_ids"]) for r in full),
        "all_codes_in_order": correct,
        "correct_positions": matched,
        "positions": total,
    }
    if "block_lengths" in full[0]:
        steps = [s for r in full for s in r["block_lengths"]]
        if not steps:
            raise ValueError("No decode steps")
        result.update(
            mean_ttft_ms=fmean(r["ttft_ms"] for r in full),
            pass_ms=sum(r["total_ms"] - r["ttft_ms"] for r in full) / len(steps),
            decisions_per_pass=sum(steps) / len(steps),
            prompt_share=sum(r["ttft_ms"] for r in full) / (full_ms * len(full)),
        )
    return result


def report(args):
    from minillm.tokenizer import tokenizer

    from ..benchmark import POLICIES
    from .protocol import sequence

    tok = tokenizer(args.model)
    data = dataset(args)
    capacity = args.longest + max(LIMITS)
    ours, other = [json.loads(p.read_bytes()) for p in args.files]
    if ours["configuration"] != POLICIES[ours["policy"]]:
        raise ValueError("Different candidate")
    if (
        other["configuration"]["max_model_len"] != capacity
        or other["configuration"]["enable_prefix_caching"] is not False
        or other["configuration"]["input_tokenizer_revision"] != rival.REQUEST["revision"]
    ):
        raise ValueError("Unexpected vLLM setup")
    result = {
        "scope": "Synthetic lookup, one launch, outside the primary comparison. Include all stops. Extract digit runs and compare in order.",
        "candidate": ours["policy"],
        "rival": other["policy"],
        "capacity": capacity,
        "sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.files],
        "groups": {},
    }
    controls = {}
    for key, config in (("reference", REFERENCE), ("compact", POLICIES["compact"])):
        path = getattr(args, key, None)
        if path:
            raw = path.read_bytes()
            ctrl = json.loads(raw)
            if ctrl["policy"] != key or ctrl["configuration"] != config:
                raise ValueError(f"Unexpected configuration for {key}")
            controls[key] = ctrl
            result[key + "_sha256"] = hashlib.sha256(raw).hexdigest()
    for trial in (ours, other, *controls.values()):
        if trial["capacity"] != capacity or set(trial["groups"]) != set(data):
            raise ValueError("Capacity or workloads differ")
    for g, rows in data.items():
        a, b = (trial["groups"][g] for trial in (ours, other))
        x, y = (stats(tok, g, batch, rows, capacity) for batch in (a, b))
        exact = sum(
            sequence(r) == sequence(s)
            for r, s in zip(a["runs"]["128"], b["runs"]["128"], strict=True)
        )
        result["groups"][g] = {
            "requests": len(rows),
            "input_sha": a["input_sha"],
            "prompt_tokens": len(rows[0]["prompt"]),
            "candidate": x,
            "rival": y,
            "equal_replies": exact,
            "cap1_speedup": y["mean_cap1_ms"] / x["mean_cap1_ms"],
            "cap128_speedup": y["mean_cap128_ms"] / x["mean_cap128_ms"],
        }
        for key, ctrl in controls.items():
            reference = ctrl["groups"][g]
            entry = stats(tok, g, reference, rows, capacity)
            for side, batch in (("candidate", a), ("rival", b)):
                entry[side + "_equal_replies"] = sum(
                    sequence(u) == sequence(v)
                    for u, v in zip(reference["runs"]["128"], batch["runs"]["128"], strict=True)
                )
            result["groups"][g][key] = entry
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    for mode in ("stage", "run", "rival", "report"):
        p = sub.add_parser(mode)
        p.add_argument("--longest", type=int, choices=BUDGETS[1:], default=8192)
        if mode == "rival":
            rival.arguments(p)
            p.add_argument("--data", type=Path, required=True)
        else:
            p.add_argument("--model", type=Path, default=Path("models/qwen3-8b"))
            p.add_argument(
                "--extra-queries",
                type=int,
                default=0,
                help="Fresh twelve-key queries at only the longest budget",
            )
            p.add_argument("--out", type=Path, required=True)
        if mode == "run":
            for key in ("fork", "work", "pctree"):
                p.add_argument("--" + key, type=Path, required=True)
            p.add_argument(
                "--policy", help="compact, quick4, reference or a DSpine policy", required=True
            )
        elif mode == "report":
            p.add_argument("--reference", type=Path)
            p.add_argument("--compact", type=Path)
            p.add_argument("files", type=Path, nargs=2)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = report(args) if args.mode == "report" else execute(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")

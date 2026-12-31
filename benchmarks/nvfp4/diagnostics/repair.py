"""Offline intervention. Repair a missed path, then let the actual verifier continue.

Only this replay can see the future. It changes a proposed leaf, never a target
decision. Later trees use the refreshed prefix, pass length and recycled pairs.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import lookup, prompt_index
from benchmarks.forktree.native import WIDTH

from ..benchmark import POLICIES, configure, prepare_engine, spine_parser
from ..comparison.paired import interval, resample
from ..comparison.protocol import sequence
from .recycling import SOURCES, Observe, decisions, token_source

SCENARIOS = (
    "observed",
    "one_in_ten",
    "one_in_four",
    "first",
    "long",
    "repeated_token",
    "new_token",
    "rank_one",
    "top_four",
    "listed",
    "absent",
    "all",
    "top_four_run",
    "listed_run",
)
SEED = 5090


def replace_leaf(nodes, suffix, length):
    """Keep the matching path and all but one unused leaf. Rebuild the ancestor masks."""
    ids, parents = nodes
    if not 1 <= length < min(len(ids), len(suffix)):
        raise ValueError(
            "A repair needs an unused slot and another decision after the miss"
        )
    parent = 0
    for token in suffix[: length - 1]:
        parent = next(
            i for i, p in enumerate(parents) if p == parent and ids[i] == token
        )
    child = suffix[length - 1]
    if any(p == parent and t == child for p, t in zip(parents, ids, strict=True)):
        raise ValueError("The missing child was already present")
    # The last node can be the tip of the accepted path. Find a different
    # leaf in that case. A parent always appears before all of its children.
    used = set(parents) | {parent}
    drop = next(i for i in reversed(range(1, len(ids))) if i not in used)
    tokens = ids[:drop] + ids[drop + 1 :] + [child]
    links = parents[:drop] + parents[drop + 1 :] + [parent]
    links = [p - int(p > drop) for p in links]
    depths, masks = [0], [1]
    for i, p in enumerate(links[1:], 1):
        if not 0 <= p < i:
            raise ValueError("Invalid tree order")
        depths.append(depths[p] + 1)
        masks.append(masks[p] | (1 << i))
    return [tokens, depths, masks], links


def repair(mode, ticket, search, length, remaining, previous, source=None):
    if mode == "observed":
        return False
    if mode in ("one_in_ten", "one_in_four"):
        return ticket < (0.1 if mode == "one_in_ten" else 0.25)
    if mode == "first":
        return length == 1
    if mode == "long":
        return length >= 16
    if mode in ("repeated_token", "new_token"):
        if source not in SOURCES:
            raise ValueError("Missing token history at the proposed repair")
        return (source == "new_token") == (mode == "new_token")
    if mode == "all":
        return True
    rank = search.miss(length - 1, remaining[length - 1], remaining[length], previous)[
        1
    ].item()
    return {
        "rank_one": rank == 1,
        "top_four": 1 <= rank <= 4,
        "listed": rank > 0,
        "absent": rank == 0,
    }[mode]


def extend(
    mode, ticket, search, nodes, suffix, length, remaining, previous, *, source=None
):
    """Reallocate leaves to consecutive misses only when their parents are on the shortlist."""
    result = None
    criterion = mode.removesuffix("_run")
    while length < len(suffix) and repair(
        criterion, ticket, search, length, remaining, previous, source
    ):
        result = replace_leaf(nodes, suffix, length)
        length += 1
        if criterion == mode:
            break
        tree, links = result
        nodes = tree[0], links
    return result, length


def walk(p, case, row, limit, mode, tickets):
    tokens = sequence(row)
    prompt = case["prompt"]
    first = p.prefill(prompt)
    if first != tokens[0]:
        raise ValueError("Changed prefill")
    p.search.reset(prompt, first, limit)
    table = prompt_index(prompt)
    offset = previous = 0
    stats = Counter(
        decisions=len(tokens) - 1, requests=1, repairs=0, eligible=0, passes=0, copies=0
    )
    while offset + 1 < len(tokens):
        guesses = lookup(table, prompt, tokens[: offset + 1])
        if guesses:
            p._copy_plan(tokens[offset], guesses)
            stats["copies"] += 1
            expected = None
        else:
            p.draft_graph.replay()
            nodes = p.search.rows[3].tolist()
            suffix = tokens[offset + 1 : offset + 1 + WIDTH]
            expected = decisions(nodes, suffix)
            if expected < len(suffix):
                stats["eligible"] += 1
                replacement, extended = extend(
                    mode,
                    tickets[offset],
                    p.search,
                    nodes,
                    suffix,
                    expected,
                    tokens[offset:],
                    previous,
                    source=token_source(prompt, tokens, offset + expected),
                )
                if replacement is not None:
                    tree, links = replacement
                    p.tree.copy_(p.tree.new_tensor(tree))
                    p.search.parents.copy_(p.search.parents.new_tensor(links))
                    stats["repairs"] += extended - expected
                    expected = extended
        p.target_graph.replay()
        result = p.search.result.tolist()
        n = result[0]
        if not 1 <= n <= WIDTH or (expected is not None and n != expected):
            raise ValueError("Verifier did not confirm the proposed path")
        if result[1 : n + 1] != tokens[offset + 1 : offset + n + 1]:
            raise ValueError("Changed a verified token or stop")
        step = stats["passes"]
        if mode == "observed" and (
            n != row["block_lengths"][step]
            or bool(guesses) != row["lookup_rounds"][step]
        ):
            raise ValueError("Changed an observed boundary")
        stats["passes"] += 1
        offset += n
        previous = n
    if mode == "observed" and stats["passes"] != len(row["block_lengths"]):
        raise ValueError("Incomplete replay")
    return stats


def price(counts, first_ms, total_ms, *, strata=None):
    """Hold observed mean cost per pass and first-token time fixed."""
    cost = (total_ms - first_ms) / counts["observed"]["passes"]
    result = {}
    # Preserve the observed and counterfactual counts for the same prompt
    # in each draw. This varies prompts, keeping the repair decisions fixed.
    if strata is not None:
        first, total, *steps = resample(strata).T
        if len(steps) != len(counts) or any((p <= 0).any() for p in steps):
            raise ValueError("Incomplete replay counts")
        original = steps[list(counts).index("observed")]
        mean = (total - first) / original
    for i, (mode, stats) in enumerate(counts.items()):
        passes = stats["passes"]
        result[mode] = dict(
            stats,
            decisions_per_pass=stats["decisions"] / passes,
            projected_speedup=total_ms / (first_ms + passes * cost),
            break_even_us=1000 * ((total_ms - first_ms) / passes - cost),
        )
        if strata is not None:
            result[mode]["interval95"] = {
                "projected_speedup": interval(total / (first + steps[i] * mean)),
                "break_even_us": interval(1000 * mean * (original / steps[i] - 1)),
            }
    return result


@torch.inference_mode()
def run(args):
    if args.local or args.out.exists():
        raise ValueError("Use calibrated weights and a new output file")
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    cfg = POLICIES[args.policy]
    if not cfg.get("pair_bonus") or cfg != trial["policies"].get(args.policy):
        raise ValueError("Expected the measured pair-reuse policy")
    args.policies = [args.policy]
    labels = ("fresh_instructions", "fresh_math") if args.fresh else MIX
    data = cases(args.fork, args.model, remaining=args.fresh)
    base, _ = prepare_engine(args)
    try:
        p = base.depth
        configure(p, args.policy)
        p.capture(search=Observe(p, args.work, cfg), ordered=True, fast_context=True)
        combined = {mode: Counter() for mode in SCENARIOS}
        first = total = 0.0
        result = {}
        strata = []
        for label in labels:
            group = trial["groups"][label]
            rows = group["rows"][args.policy]
            if group["input_sha"] != digest(data[label]):
                raise ValueError("Changed replay prompts")
            counts = {mode: Counter() for mode in SCENARIOS}
            samples = []
            for case, row in zip(data[label], rows, strict=True):
                if case["index"] != row["index"]:
                    raise ValueError("Changed request order")
                # Same draw for the same request and absolute prefix, even
                # when two scenarios reached it via different paths.
                rng = random.Random(f"{SEED}-{label}-{case['index']}")
                tickets = [rng.random() for _ in range(group["limit"])]
                sample = [row["ttft_ms"], row["total_ms"]]
                for mode, aggregate in counts.items():
                    stats = walk(p, case, row, group["limit"], mode, tickets)
                    aggregate.update(stats)
                    combined[mode].update(stats)
                    sample.append(stats["passes"])
                samples.append(sample)
            strata.append(samples)
            t = sum(r["ttft_ms"] for r in rows)
            dt = sum(r["total_ms"] for r in rows)
            result[label] = price(counts, t, dt, strata=[samples])
            first += t
            total += dt
            print(label, {k: r["passes"] for k, r in counts.items()}, flush=True)
        result["combined"] = price(combined, first, total, strata=strata)
    finally:
        base.close()
    report = {
        "trial_sha": hashlib.sha256(raw).hexdigest(),
        "policy": args.policy,
        "scope": "Offline oracle. At most one known correction per eligible tree, except that _run modes extend the same path while its candidates meet the criterion. All later passes rerun. Copies, full trees and final decisions are ineligible. Rates are projections at the observed mean decode cost and original prefill time. Break-even is extra microseconds per resulting pass. The two random scenarios use one seed. Intervals use 10,000 paired prompt resamples within tasks, keeping these repairs fixed.",
        "seed": SEED,
        "groups": result,
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("--fresh", action="store_true")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

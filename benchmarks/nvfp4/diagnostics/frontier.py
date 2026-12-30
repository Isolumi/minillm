"""Measure missed continuations under the live history-dependent DSpine policy.

A longer pass can change where the next draft starts and which cost table it
uses. Record all three trees for each committed prefix before consulting the
reference suffix. No counterfactual proposal is sent to the verifier.
"""

import hashlib
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import lookup, prompt_index
from benchmarks.forktree.native import WIDTH

from .. import spine
from ..benchmark import POLICIES, configure, prepare_engine, spine_parser
from ..comparison.protocol import sequence
from ..coverage import rank
from .trees import SpineTree

WIDTHS = (16, 32, 48, 64)
HISTORY = (0, 1, 9)


def state(previous):
    return 0 if not previous else 1 if previous <= 8 else 2


class Pass(NamedTuple):
    # Include the final target decision in every count, even at the stop or limit.
    counts: tuple
    copied: bool = False
    # None means no repairable miss. Zero means outside the 128 guesses.
    rank: int | None = None
    outside_projection: bool = False

    def decisions(self, width=WIDTH):
        return self.counts[WIDTHS.index(width)]


def walk(table, width=WIDTH):
    """Replay the exact sequence of pass boundaries for a fixed slot budget."""
    i = last = 0
    while i < len(table):
        item = table[i][state(last)]
        last = item.decisions(width)
        if not 1 <= last <= min(WIDTH, len(table) - i):
            raise ValueError("Invalid pass length")
        yield item
        i += last


def expected(table, eligible, probability):
    """Change one edge at each eligible miss, then price the resulting prefix and history."""
    if not 0 <= probability <= 1:
        raise ValueError("Invalid repair probability")
    cost = [[0.0] * 3 for _ in range(len(table) + 1)]
    for i in range(len(table) - 1, -1, -1):
        for bucket, step in enumerate(table[i]):
            n = step.decisions()
            end = i + n
            if not 1 <= n <= WIDTH or end > len(table):
                raise ValueError("Invalid pass length")
            value = cost[end][state(n)]
            if step.rank is not None:
                if step.copied or end == len(table) or n == WIDTH:
                    raise ValueError("Cannot extend a completed path")
                if eligible(n, step.rank):
                    value += probability * (cost[end + 1][state(n + 1)] - value)
            cost[i][bucket] = value + 1
    return cost[0][0]


def calls_remaining(steps, *, give_back=0, choose_prices=False):
    """Best possible pass count for every (prefix, previous length class).

    A row of steps contains the three measured 32-slot pass lengths. In the
    ordinary replay we use exactly one. In hindsight we can also ask how much
    freedom there is to choose another schedule or restart *earlier* along the
    verified path. A restart still has to make at least one token of progress.
    """
    if type(give_back) is not int or not 0 <= give_back < WIDTH:
        raise ValueError("Cannot give back an entire pass")
    n = len(steps)
    cost = [[0] * len(HISTORY) for _ in range(n + 1)]
    for i in reversed(range(n)):
        row = steps[i]
        if len(row) != len(HISTORY) or any(
            type(s) is not int or not 1 <= s <= min(n - i, WIDTH) for s in row
        ):
            raise ValueError("Expected three valid pass lengths per prefix")
        for h, s in enumerate(row):
            cost[i][h] = 1 + min(
                cost[i + t][state(t)] for t in range(max(1, s - give_back), s + 1)
            )
        if choose_prices:
            cost[i] = [min(cost[i])] * len(HISTORY)
    return cost


def restart_effects(table):
    """Change one boundary at a time. The replay thereafter is unmodified."""
    steps = [[p.decisions() for p in row] for row in table]
    cost = calls_remaining(steps)
    counts = Counter()
    i = 0
    for p in walk(table):
        n = p.decisions()
        i += n
        if p.rank is None:
            continue
        if n == WIDTH or i == len(table) or p.copied:
            raise ValueError("Cannot extend a completed path")
        saved = cost[i][state(n)] - cost[i + 1][state(n + 1)]
        counts["eligible"] += 1
        counts["fewer" if saved > 0 else "more" if saved < 0 else "same"] += 1
        counts["net_saved"] += saved
    return counts


class Observe(spine.Tree):
    def __init__(self, engine, work, costs):
        super().__init__(engine, work, costs=costs)
        self.large = SpineTree(engine, work, WIDTHS[-1], costs=self.costs)
        self.trace = torch.empty((3, WIDTHS[-1], 4), device="cuda", dtype=torch.int32)
        self.large_tree = torch.empty((3, WIDTHS[-1]), device="cuda", dtype=torch.long)
        self.allowed = set(engine.mapping.tolist())

    def plan(self, root, ids, values, bias, tree, *, query):
        super().plan(root, ids, values, bias, tree, query=query)
        self.ids, self.values, self.bias = ids, values, bias
        for target, last in zip(self.trace.unbind(), HISTORY, strict=True):
            self.large.result[:1].fill_(last)
            self.large.build(root, ids, values, bias, self.large_tree)
            target.copy_(self.large.nodes)


def conditional_ranks(output, ids, scores, bias, costs):
    """One-based diagnostic ranks using the actual BF16 products from the tree.

    We only interpret the first miss after a connected path. Its parent is
    either the root or a token from the preceding shortlist. All other ranks
    are ignored. Within one sibling set, mass and depth penalties are common.
    """
    n, depth, _ = ids.shape
    seq = ids.new_tensor(output + [0] * depth).unfold(0, depth + 1, 1)[:n]
    target = seq[:, 1:]
    previous = (ids[:, :-1] == target[:, :-1, None]).int().argmax(-1)
    parent = torch.nn.functional.pad(previous, (1, 0))
    rows = torch.arange(n, device=ids.device)[:, None]
    steps = torch.arange(depth, device=ids.device)
    bonus = bias[rows, steps, parent].float()
    segment = torch.where(steps == 0, 0, torch.where(steps < 4, 1, 2))
    return torch.stack(
        [
            rank(scores.float() + bonus * prices[segment, 1, None], ids, target)
            for prices in costs
        ],
        dim=1,
    ).tolist()


def path(nodes, suffix):
    """Keep only the connected sequence of exact child IDs, in increasing slot order."""
    slots = []
    parent = 0
    for slot, (tok, _, p, _) in enumerate(nodes[1:], 1):
        if len(slots) >= len(suffix):
            break
        if p == parent and tok == suffix[len(slots)]:
            slots.append(slot)
            parent = slot
    return slots


def outcomes(prompt, output, trees, ranks, projection):
    n = len(output) - 1
    if n < 0 or len(trees) != n or len(ranks) != n:
        raise ValueError("Expected one tree and rank record per decode prefix")
    table = []
    index = prompt_index(prompt)
    for i, (choices, orders) in enumerate(zip(trees, ranks, strict=True)):
        if len(choices) != len(HISTORY) or len(orders) != len(HISTORY):
            raise ValueError("Missing previous-pass history")
        guesses = lookup(index, prompt, output[: i + 1])
        # Never award a proposal for the final decision.
        suffix = output[i + 1 : min(i + WIDTH, n)]
        if guesses:
            length = 1
            for a, b in zip(guesses, suffix):
                if a != b:
                    break
                length += 1
            table.append((Pass((length,) * len(WIDTHS), copied=True),) * len(HISTORY))
            continue
        line = []
        for nodes, order in zip(choices, orders, strict=True):
            slots = path(nodes, suffix)
            counts = tuple(1 + bisect_left(slots, width) for width in WIDTHS)
            accepted = counts[WIDTHS.index(WIDTH)] - 1
            if accepted == spine.DEPTH or accepted == len(suffix):
                line.append(Pass(counts))
            else:
                outside = suffix[accepted] not in projection
                line.append(
                    Pass(counts, rank=order[accepted], outside_projection=outside)
                )
        table.append(tuple(line))
    return table


def collect(engine, prompt, row, limit):
    output, meta = engine.generate(prompt, limit)
    if output != sequence(row) or any(
        meta[key] != row[key] for key in ("block_lengths", "lookup_rounds")
    ):
        raise ValueError("Instrumented run disagrees with the timed request")
    n = len(output) - 1
    if not n:
        return []
    start = len(prompt)
    draft = engine.cache[-2 * len(engine.dlayers) :]
    saved = draft[:, start : start + n].clone()
    draft[:, start:].zero_()
    probe = engine.search
    tape = [
        probe.trace,
        probe.ids,
        probe.values,
        probe.bias,
        engine.tree[0],
        probe.parents,
    ]
    stores = [x.new_empty((n, *x.shape)) for x in tape]
    order = torch.arange(WIDTH, device="cuda")
    seq = engine.buf.new_tensor(output)
    previous = [1] * n
    previous[0] = 0
    cursor = 0
    for count in row["block_lengths"][:-1]:
        cursor += count
        previous[cursor] = count
    for i in range(n):
        if i:
            draft[:, start + i - 1].copy_(saved[:, i - 1])
        engine.pos.copy_(order + start + i)
        engine.lengths[1:].fill_(start + i + WIDTH)
        engine.buf[0, :1].copy_(seq[i : i + 1])
        probe.result[:1].fill_(previous[i])
        engine.draft_graph.replay()
        for dst, src in zip(stores, tape, strict=True):
            dst[i].copy_(src)
    traces, ids, values, bias, selected, parents = stores
    history = ids.new_tensor([state(v) for v in previous])
    prefix = traces[torch.arange(n, device="cuda"), history, :WIDTH]
    if not torch.equal(prefix[:, :, 0].long(), selected) or not torch.equal(
        prefix[:, :, 2], parents
    ):
        raise ValueError(
            "Extended tree did not begin with the original planner's tokens and parents"
        )
    ranks = conditional_ranks(output, ids, values, bias, probe.costs)
    return outcomes(prompt, output, traces.tolist(), ranks, probe.allowed)


def summarize(examples):
    """Estimate savings at fixed replies, first-token cost and each request's mean pass cost."""
    rules = {
        "zero_accepted": lambda n, r: n == 1,
        "zero_or_one_accepted": lambda n, r: n <= 2,
        "two_or_more_accepted": lambda n, r: n > 2,
        "in_shortlist": lambda n, r: r > 0,
        "rank_1_to_4": lambda n, r: 1 <= r <= 4,
        "outside_top_8": lambda n, r: r == 0 or r > 8,
        "absent_from_shortlist": lambda n, r: r == 0,
        "any_miss": lambda n, r: True,
    }
    events, progress, ranks = Counter(), Counter(), Counter()
    total = first = decisions = visible = passes = 0
    items = []
    for row, table in examples:
        recorded = list(walk(table))
        if [p.decisions() for p in recorded] != row["block_lengths"] or [
            p.copied for p in recorded
        ] != row["lookup_rounds"]:
            raise ValueError("The replay must recover every live pass and lookup")
        if len(table) != len(sequence(row)) - 1:
            raise ValueError("Unmatched decisions")
        visible += len(row["output_ids"])
        total += row["total_ms"]
        first += row["ttft_ms"]
        decisions += len(table)
        passes += len(recorded)
        if not recorded:
            continue
        items.append((table, (row["total_ms"] - row["ttft_ms"]) / len(recorded)))
        for i, step in enumerate(recorded):
            count = step.decisions()
            progress[count] += 1
            if step.copied:
                events["prompt_copy"] += 1
            elif i + 1 == len(recorded):
                events["stop_or_limit"] += 1
            elif count == WIDTH:
                events["depth_limit"] += 1
            elif step.rank is None:
                raise ValueError("Unclassified miss")
            else:
                ranks[step.rank] += 1
                if not step.rank:
                    events[
                        "outside_projection"
                        if step.outside_projection
                        else "outside_shortlist"
                    ] += 1
                elif step.decisions(48) > count:
                    events["next_16_slots"] += 1
                elif step.decisions(64) > count:
                    events["slots_49_to_64"] += 1
                else:
                    events["in_shortlist_beyond_64"] += 1
    if not passes or not total > first >= 0:
        raise ValueError("Expected at least one timed pass")

    def price(counts):
        steps = elapsed = 0.0
        for table, ms in items:
            n = counts(table)
            steps += n
            elapsed += ms * n
        if not (0 < steps <= decisions and 0 <= elapsed):
            raise ValueError("Invalid total pass estimate")
        return {
            "passes": steps,
            "decisions_per_pass": decisions / steps,
            "tokens_s": 1000 * visible / (first + elapsed),
            "speedup": total / (first + elapsed),
            "break_even_us_per_pass": 1000 * (total - first - elapsed) / steps,
        }

    changes = Counter()
    for table, _ in items:
        changes.update(restart_effects(table))

    def hindsight(**kwargs):
        def remaining(table):
            steps = [[p.decisions() for p in row] for row in table]
            return calls_remaining(steps, **kwargs)[0][0]

        return price(remaining)

    return {
        "requests": len(examples),
        "passes": passes,
        "decisions": decisions,
        "decisions_per_pass": decisions / passes,
        "visible_tokens": visible,
        "tokens_s": 1000 * visible / total,
        "progress_histogram": dict(sorted(progress.items())),
        "outcomes": dict(events),
        "miss_ranks": dict(sorted(ranks.items())),
        "one_boundary": dict(changes),
        "hindsight": {
            "restart_one_earlier": hindsight(give_back=1),
            "restart_any_earlier": hindsight(give_back=WIDTH - 1),
            "choose_prices": hindsight(choose_prices=True),
            "both": hindsight(give_back=WIDTH - 1, choose_prices=True),
        },
        "width": {w: price(lambda t, w=w: sum(1 for _ in walk(t, w))) for w in WIDTHS},
        "one_more": {
            label: {
                p: price(lambda t, rule=rule, p=p: expected(t, rule, p))
                for p in (0.1, 0.25, 0.5, 1.0)
            }
            for label, rule in rules.items()
        },
    }


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local:
        raise ValueError("Use calibrated weights and a new output path")
    blob = args.trial.read_bytes()
    trial = json.loads(blob)
    cfg = POLICIES[args.policy]
    if (
        cfg.get("previous_pass_cutoff") != HISTORY[-1] - 1
        or cfg.get("pair_bonus")
        or trial["policies"].get(args.policy) != cfg
    ):
        raise ValueError("Expected an adaptive run with only previous-pass length as history")
    args.policies = [args.policy]
    inputs = cases(args.fork, args.model, remaining=args.fresh)
    labels = ("fresh_instructions", "fresh_math") if args.fresh else MIX
    data = {}
    base, _ = prepare_engine(args)
    try:
        p = base.depth
        configure(p, args.policy)
        p.capture(
            search=Observe(p, args.work, cfg["tree_prices"]),
            ordered=True,
            fast_context=True,
        )
        for label in labels:
            part = trial["groups"][label]
            if part["input_sha"] != digest(inputs[label]):
                raise ValueError(f"Unexpected prompts for {label}")
            data[label] = []
            for sample, row in zip(
                inputs[label], part["rows"][args.policy], strict=True
            ):
                if row["index"] != sample["index"]:
                    raise ValueError("Request order changed")
                table = collect(p, sample["prompt"], row, part["limit"])
                data[label].append((row, table))
            print(label, len(data[label]), flush=True)
    finally:
        base.close()
    groups = {name: summarize(pairs) for name, pairs in data.items()}
    groups["combined"] = summarize([pair for batch in data.values() for pair in batch])
    result = {
        "policy": args.policy,
        "trial_sha": hashlib.sha256(blob).hexdigest(),
        "scope": (
            "Replay all three previous-pass states at every prefix using the committed draft KV. "
            "Require every timed pass, prompt lookup and stop to match. Miss ranks refer to the "
            "128 parent-conditioned candidates, with zero for an absent ID. The projection "
            "covers 98,304 IDs. Outside-shortlist counts exclude IDs outside the projection. "
            "All slot counts "
            "include the known root. The 32-slot row is measured. Other widths and hypothetical "
            "repairs keep each request's mean decode cost per pass, prefill time and output fixed. "
            "An eligible repair adds one correct draft token with the stated probability, "
            "then follows the resulting prefix and history. The one_boundary counts change "
            "only one eligible miss at a time. Hindsight minimizes calls by allowing an "
            "earlier restart within the verified path, free choice among the three pricing "
            "tables, or both. It knows future replies and cannot be used to generate them. "
            "These scenarios overlap."
        ),
        "groups": groups,
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.set_defaults(policy="adaptive4")
    cli.add_argument("trial", type=Path)
    cli.add_argument("--fresh", action="store_true")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

"""At each real draft position, separate the effects of retained and rejected pairs."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import lookup, prompt_index
from benchmarks.forktree.native import WIDTH

from .. import spine
from ..benchmark import POLICIES, configure, prepare_engine, spine_parser
from ..comparison.protocol import sequence
from ..coverage import rank
from .frontier import state

MODES = ("none", "committed", "rejected", "both")


class Observe(spine.Tree):
    def __init__(self, p, work, cfg):
        params = {"costs": cfg["tree_prices"], "pair_bonus": cfg["pair_bonus"]}
        super().__init__(p, work, parallel_prices=cfg.get("parallel_prices", False), **params)
        self.plain = spine.Tree(p, work, costs=cfg["tree_prices"])
        self.filtered = spine.Tree(p, work, **params)
        self.buffer = torch.empty((3, WIDTH), device="cuda", dtype=torch.long)
        self.lane = torch.arange(WIDTH, device="cuda", dtype=torch.int32)
        self.rows = torch.empty((4, 2, WIDTH), device="cuda", dtype=torch.long)

    def save(self, i, nodes, parents):
        self.rows[i, 0].copy_(nodes[0])
        self.rows[i, 1].copy_(parents)

    def plan(self, root, ids, values, bias, tree, *, query):
        super().plan(root, ids, values, bias, tree, query=query)
        self.save(3, tree, self.parents)
        self.last = ids, values, bias
        # Only the ordinary live tree above goes to Qwen. Each shadow planner
        # uses the identical draft scores and previous actual pass length.
        self.plain.result.copy_(self.result)
        self.plain.plan(root, ids, values, bias, self.buffer, query=query)
        self.save(0, self.buffer, self.plain.parents)
        self.filtered.result.copy_(self.result)
        # The verifier's commit mask includes the root. Padded copy rows
        # already have a negative token ID in the previous pair list.
        selected = ((self.result[WIDTH + 2] >> self.lane) & 1).bool()
        for i, mask in enumerate((selected, ~selected), 1):
            self.filtered.pairs.copy_(torch.where(mask[:, None], self.pairs, -1))
            self.filtered.plan(root, ids, values, bias, self.buffer, query=query)
            self.save(i, self.buffer, self.filtered.parents)

    def miss(self, depth, parent, token, previous):
        ids, base, bias = self.last
        slot = 0 if depth == 0 else ids[depth - 1].eq(parent).int().argmax()
        segment = 0 if depth == 0 else 1 if depth < 4 else 2
        scale = self.costs[state(previous), segment, 1]
        logits = base[depth].float() + scale * bias[depth, slot].float()
        options = ids[depth]
        matches = (self.pairs[:, 0] == parent) & (previous > 0)
        bonus = ((options[:, None] == self.pairs[:, 1]) & matches).any(-1)
        target = options.new_tensor(token)
        plain = rank(logits, options, target)
        hinted = rank(logits + self.pair_bonus * bonus, options, target)
        return torch.stack([plain, hinted, matches.any(), ((options == token) & bonus).any()])


def decisions(tree, suffix):
    """One target decision follows the last match, also when a stop or cap is reached."""
    tokens, parents = tree
    accepted = current = 0
    for slot in range(1, WIDTH):
        if accepted + 1 >= len(suffix):
            break
        if parents[slot] == current and tokens[slot] == suffix[accepted]:
            accepted += 1
            current = slot
    return accepted + 1


def inspect(p, prompt, row, limit, counts):
    seq = sequence(row)
    first = p.prefill(prompt)
    if first != seq[0]:
        raise ValueError("Prefill changed")
    search = p.search
    search.reset(prompt, first, limit)
    table = prompt_index(prompt)
    offset = previous = 0
    counts["requests"] += 1
    for length, copied in zip(row["block_lengths"], row["lookup_rounds"], strict=True):
        guesses = lookup(table, prompt, seq[: offset + 1])
        if bool(guesses) != copied:
            raise ValueError("Prompt lookup changed")
        counts["passes"] += 1
        counts["decisions"] += length
        if guesses:
            counts["copies"] += 1
            for mode in MODES:
                counts[mode] += length
            p._copy_plan(seq[offset], guesses)
        else:
            p.draft_graph.replay()
            trees = search.rows.tolist()
            suffix = seq[offset + 1 : offset + 1 + WIDTH]
            progress = [decisions(t, suffix) for t in trees]
            if progress[-1] != length or (not offset and len(set(progress)) != 1):
                raise ValueError("Planner no longer matches the recorded path")
            for mode, count in zip(MODES, progress, strict=True):
                counts[mode] += count
            counts["more"] += progress[-1] > progress[0]
            counts["fewer"] += progress[-1] < progress[0]
            if offset + length == len(seq) - 1:
                counts["end_or_cap"] += 1
            elif length == WIDTH:
                counts["full"] += 1
            else:
                counts["misses"] += 1
                counts["zero_accepted"] += length == 1
                index = offset + length
                before, after, seen, offered = search.miss(
                    length - 1, seq[index - 1], seq[index], previous
                ).tolist()
                counts["absent"] += after == 0
                counts["rank_1"] += after == 1
                counts["rank_2_to_4"] += 2 <= after <= 4
                counts["rank_5_plus"] += after > 4
                counts["seen_parent"] += seen
                counts["correct_hint"] += offered
                counts["rank_improved"] += 0 < after < before
                counts["rank_worsened"] += after > before
        p.target_graph.replay()
        result = search.result.tolist()
        if result[0] != length or result[1 : length + 1] != seq[offset + 1 : offset + length + 1]:
            raise ValueError("Verifier changed a token, stop or pass length")
        offset += length
        previous = length
    if offset + 1 != len(seq):
        raise ValueError("Incomplete reply")


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local:
        raise ValueError("Use calibrated weights and a new output path")
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    cfg = POLICIES[args.policy]
    if not cfg.get("pair_bonus") or cfg != trial["policies"].get(args.policy):
        raise ValueError("Expected a timed run with pair reuse")
    args.policies = [args.policy]
    data = cases(args.fork, args.model, remaining=args.fresh)
    labels = ("fresh_instructions", "fresh_math") if args.fresh else MIX
    groups = {}
    base, _ = prepare_engine(args)
    try:
        p = base.depth
        configure(p, args.policy)
        p.capture(search=Observe(p, args.work, cfg), ordered=True, fast_context=True)
        for label in labels:
            part = trial["groups"][label]
            if part["input_sha"] != digest(data[label]):
                raise ValueError("Prompt set changed")
            counts = groups[label] = Counter()
            for item, row in zip(data[label], part["rows"][args.policy], strict=True):
                if item["index"] != row["index"]:
                    raise ValueError("Changed request order")
                inspect(p, item["prompt"], row, part["limit"], counts)
            print(label, counts, flush=True)
    finally:
        base.close()
    groups["combined"] = sum(groups.values(), Counter())
    result = {
        "trial_sha": hashlib.sha256(raw).hexdigest(),
        "policy": args.policy,
        "scope": (
            "Keep the measured starting positions, previous choices and proposal scores fixed. "
            "The four totals count decisions with no hints, committed pairs, rejected pairs, "
            "or both. Only both is a complete generation path. Copies are the same in all four. "
            "Miss ranks compare candidates under the recorded parent. Exclude copies, full "
            "trees, stops and capped endings from misses."
        ),
        "groups": groups,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.set_defaults(policy="recycle4")
    cli.add_argument("trial", type=Path)
    cli.add_argument("--fresh", action="store_true")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

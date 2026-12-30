"""Separate missing tokens from ranking errors. This probe requires recorded replies.

Only the ordinary draft reaches Qwen. Replay interventions in a separate graph
on the saved draft KV, with the original tree budget and adaptive planner.
"""

import copy
import ctypes as C
import hashlib
import json
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import BF, lookup, prompt_index
from benchmarks.forktree.native import WIDTH, check, pointers

from .. import spine
from ..benchmark import POLICIES, prepare_engine, spine_parser, variant
from ..comparison.protocol import sequence
from .frontier import HISTORY, state

OPTIONS = [(offer, boost) for boost in (0, 0.5, 1, 2, 4, 8) for offer in (False, True)]
PADDED = 160


class Observe(spine.Draft):
    def __init__(self, draft):
        # Share the loaded matrices and record the input to the last bridge.
        self.__dict__.update(vars(draft))

    def bridge(self, x, i, root, residual=None):
        raw, query = super().bridge(x, i, root, residual)
        if query is not None:
            self.raw = raw
        return raw, query


class Probe(spine.Tree):
    def __init__(self, p, work, prices):
        super().__init__(p, work, costs=prices)
        self.engine = p
        self.lib_probe = C.CDLL(str((work / "shortlist.so").resolve()))
        self.lib_probe.replay.argtypes = [C.c_void_p] * 10 + [C.c_int]
        self.design = torch.tensor(OPTIONS, device="cuda", dtype=torch.float32)
        shape = (len(OPTIONS), len(HISTORY))
        self.steps = torch.empty(shape, device="cuda", dtype=torch.int)
        self.nodes = torch.empty((*shape, 3, WIDTH), device="cuda", dtype=torch.long)
        self.up = torch.empty((*shape, WIDTH), device="cuda", dtype=torch.int)
        self.answer = torch.full((WIDTH,), -1, device="cuda", dtype=torch.long)

    def plan(self, root, ids, values, bias, tree, *, query):
        super().plan(root, ids, values, bias, tree, query=query)
        # Neither tree nor the real planner's parent pointers are ever written below.
        p = self.engine
        self.answer[:1].copy_(root[0, :1])
        label = self.answer[1:]
        m = spine.SHORTLIST
        missing = (label >= 0) & (ids != label[:, None]).all(1)
        extended = ids.new_zeros((spine.DEPTH, PADDED))
        extended[:, :m].copy_(ids)
        extended[:, m].copy_(label.clamp_min(0))
        scores = torch.empty_like(extended, dtype=BF)
        grid = (spine.DEPTH * PADDED,)
        stops = p.eos if p.exclude_draft_stops else (-1, -1)
        spine._base_score[grid](
            p.spine.raw,
            p.final_norm,
            p.head,
            extended,
            scores,
            PADDED,
            *stops,
            num_warps=4,
        )
        scores[:, m].copy_(torch.where(missing, scores[:, m], -float("inf")))
        scores[:, m + 1 :].fill_(-float("inf"))
        left = scores.new_empty((*extended.shape, 512))
        right = torch.empty_like(left)
        spine._edges[grid](
            root,
            extended,
            p.spine.send,
            p.spine.gains,
            query,
            left,
            right,
            PADDED,
            num_warps=4,
        )
        edges = torch.bmm(left, right.transpose(1, 2))
        # Preserve existing scores exactly even if a larger batch changes GEMM rounding.
        scores[:, :m].copy_(values)
        edges[:, :m, :m].copy_(bias)
        check(
            self.lib_probe.replay(
                *pointers(
                    self.answer,
                    extended,
                    scores,
                    edges,
                    self.costs,
                    self.design,
                    self.nodes,
                    self.up,
                    self.steps,
                ),
                self.steps.numel(),
            )
        )


def paths(prompt, output, tape):
    """Follow each intervention's own positions and preceding pass lengths."""
    n = len(output) - 1
    if n != len(tape) or n < 0:
        raise ValueError("Expected one observation for each decode prefix")
    table = prompt_index(prompt)
    for option in range(len(OPTIONS)):
        pos = last = 0
        steps, copied = [], []
        while pos < n:
            guesses = lookup(table, prompt, output[: pos + 1])
            if guesses:
                count = 1
                for u, v in zip(guesses, output[pos + 1 : n]):
                    if u != v:
                        break
                    count += 1
            else:
                accepted = tape[pos][option][state(last)]
                if not 0 <= accepted < WIDTH:
                    raise ValueError("Invalid accepted prefix")
                count = min(accepted + 1, n - pos)
            steps.append(count)
            copied.append(bool(guesses))
            pos += count
            last = count
        yield steps, copied


def replay(p, ref, prompt, row, limit):
    output, meta = ref.generate(prompt, limit)
    if output != sequence(row) or any(
        meta[k] != row[k] for k in ("block_lengths", "lookup_rounds")
    ):
        raise ValueError("Timed sequence, stop or pass boundaries changed")
    offset = len(prompt)
    n = len(output) - 1
    cache = p.cache[-2 * len(p.dlayers) :]
    saved = cache[:, offset : offset + n].clone()
    cache[:, offset:].zero_()
    sequence_ids = p.buf.new_tensor(output + [-1] * WIDTH)
    order = torch.arange(WIDTH, device="cuda")
    search = p.search
    tape = search.steps.new_empty((n, *search.steps.shape))
    for i in range(n):
        p.buf[0, :1].copy_(sequence_ids[i : i + 1])
        p.pos.copy_(order + i + offset)
        p.lengths[1:].fill_(i + offset + WIDTH)
        search.answer.copy_(sequence_ids[i : i + WIDTH])
        p.draft_graph.replay()
        tape[i].copy_(search.steps)
        cache[:, offset + i].copy_(saved[:, i])
    runs = list(paths(prompt, output, tape.tolist()))
    if runs[0] != (row["block_lengths"], row["lookup_rounds"]):
        raise ValueError("Control replay disagrees with the timed run")
    return [len(steps) for steps, _ in runs]


def summarize(rows):
    decisions = sum(sum(row["block_lengths"]) for row, _ in rows)
    timed = sum(row["total_ms"] for row, _ in rows)
    effects = []
    for i, (offer, boost) in enumerate(OPTIONS):
        passes = sum(counts[i] for _, counts in rows)
        hypothetical = 0
        for row, counts in rows:
            original = len(row["block_lengths"])
            elapsed = row["total_ms"]
            if original:
                elapsed = (
                    row["ttft_ms"] + (elapsed - row["ttft_ms"]) * counts[i] / original
                )
            hypothetical += elapsed
        effects.append(
            {
                "add_missing": offer,
                "correct_edge_logit_bonus": boost,
                "passes": passes,
                "fixed_cost_ratio": timed / hypothetical,
            }
        )
    return {"requests": len(rows), "decisions": decisions, "scenarios": effects}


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
    inputs = cases(args.fork, args.model)
    measured = {}
    base, weights = prepare_engine(args)
    try:
        ref = variant(base, weights, args.policy, args.pctree)
        p = copy.copy(ref)
        p.spine = Observe(ref.spine)
        p.capture(
            search=Probe(p, args.work, cfg["tree_prices"]),
            ordered=True,
            fast_context=True,
        )
        for group in MIX:
            part = trial["groups"][group]
            if part["input_sha"] != digest(inputs[group]):
                raise ValueError("Prompt set changed")
            measured[group] = []
            for sample, row in zip(
                inputs[group], part["rows"][args.policy], strict=True
            ):
                if sample["index"] != row["index"]:
                    raise ValueError("Request order changed")
                counts = replay(p, ref, sample["prompt"], row, part["limit"])
                measured[group].append((row, counts))
            print(group, summarize(measured[group])["scenarios"][:2], flush=True)
    finally:
        base.close()
    groups = {k: summarize(v) for k, v in measured.items()}
    groups["combined"] = summarize(
        [pair for rows in measured.values() for pair in rows]
    )
    result = {
        "policy": args.policy,
        "trial_sha": hashlib.sha256(blob).hexdigest(),
        "scope": (
            "Offline interventions with known suffixes. Adding a missing choice preserves the "
            "other 128 scores and gives it the draft model's own score. The bonus alters the "
            "edge with the recorded predecessor and child. Hold the reply, prefill time and "
            "per-request mean pass cost fixed. Ratios are projections, not measured throughput."
        ),
        "groups": groups,
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.set_defaults(policy="qkv4")
    cli.add_argument("trial", type=Path)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

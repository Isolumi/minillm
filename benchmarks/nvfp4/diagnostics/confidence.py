"""Which decisions end a speculative path? Score the exact same stream without the draft."""

import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import torch

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.native import WIDTH
from benchmarks.pctree.parallel import COMPACT, vocabulary
from minillm.tokenizer import tokenizer

from ..benchmark import POLICIES, configure, prepare_engine, spine_parser
from ..comparison.protocol import sequence
from ..engine import Engine

PROBABILITY = (0.25, 0.5, 0.9, 0.99)
LABELS = ("below_25", "25_to_50", "50_to_90", "90_to_99", "99_and_up")


class Scores(Engine):
    def _score(self, last):
        chosen = super()._score(last)
        if not torch.cuda.is_current_stream_capturing():
            # Prefill also calls _score. Keep the captured decode outputs alive.
            return chosen
        # Keep the actual shortlist decision. Evaluate its probability with a
        # separate, full projection in FP32, even if its dense rank is not one.
        scores = torch.mm(last, self.head.T, out_dtype=torch.float32)
        winner = scores.gather(1, chosen[:, None])[:, 0]
        probability = (winner - scores.logsumexp(1)).exp()
        scores.scatter_(1, chosen[:, None], -math.inf)
        margin = winner - scores.amax(1)
        self.confidence = torch.stack([probability, margin], -1)
        return chosen


def replay(p, prompt, ids):
    if not ids or p.prefill(prompt) != ids[0]:
        raise ValueError("First token changed")
    values = []
    for lo in range(0, len(ids) - 1, WIDTH):
        n = min(WIDTH, len(ids) - lo - 1)
        p._copy_plan(ids[lo], ids[lo + 1 : lo + n])
        p.target_graph.replay()
        if p.choices[:n].tolist() != ids[lo + 1 : lo + n + 1]:
            raise ValueError("Different causal decision")
        values.extend(p.confidence[:n].tolist())
        p.pos.add_(n)
        p.lengths[1:].add_(n)
    return values


def label(piece):
    if piece.isspace():
        return "whitespace"
    if piece.strip().isdecimal():
        return "number"
    if any(c.isalpha() for c in piece):
        return "text"
    return "punctuation_or_other"


def events(row, depth):
    """Label each verified decision, excluding forced boundaries from misses."""
    n = len(sequence(row)) - 1
    offset = 0
    for size, copied in zip(row["block_lengths"], row["lookup_rounds"], strict=True):
        if not 1 <= size <= (WIDTH if copied else depth + 1):
            raise ValueError("Impossible pass length")
        for j in range(size):
            offset += 1
            if copied:
                kind = "copy"
            elif j + 1 < size:
                kind = "accepted"
            elif offset == n:
                kind = "end_or_cap"
            elif j == depth:
                kind = "depth_limit"
            else:
                kind = "miss"
            yield kind, j
    if offset != n:
        raise ValueError("Missing pass decisions")


def observe(counts, row, depth, stats, vocab, category):
    steps = events(row, depth)
    for (kind, pos), token, (p, margin) in zip(steps, sequence(row)[1:], stats, strict=True):
        if not (0 <= p <= 1.00001 and math.isfinite(margin)):
            raise ValueError("Invalid dense score")
        counts["totals"][kind] += 1
        if kind not in ("accepted", "miss"):
            continue
        probability = LABELS[bisect_right(PROBABILITY, p)]
        depth_group = (
            "first" if not pos else "2_to_4" if pos < 4 else "5_to_8" if pos < 8 else "9_plus"
        )
        overlap = "outside" if token not in vocab else "inside"
        if kind == "accepted" and overlap == "outside":
            raise ValueError("Unreachable draft token")
        for field, value in (
            ("probability", probability),
            ("token", category(token)),
            ("depth", depth_group),
            ("vocabulary", overlap),
        ):
            counts[f"{field}/{value}"][kind] += 1
        if pos == 0:
            counts[f"first_probability/{probability}"][kind] += 1
        if margin < 0.125:
            counts["dense_margin_below_0.125"][kind] += 1
        if margin < 0:
            counts["dense_margin_negative"][kind] += 1


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    policies = ("quick4", args.policy)
    if any(trial["policies"].get(name) != POLICIES[name] for name in policies):
        raise ValueError("Expected matched DSpark and DSpine trials")
    inputs = cases(args.fork, args.model)
    tok = tokenizer(args.model)
    categories = {}

    def category(item):
        if item not in categories:
            categories[item] = label(tok.decode([item]))
        return categories[item]

    args.policies = ["quick4"]
    p, w = prepare_engine(args, engine=Scores, draft=False)
    try:
        configure(p, "quick4", draft=False)
        if p.basis[2] != trial["environment"].get("basis_sha"):
            raise ValueError("Changed target head")
        p.capture(ordered=False, fast_context=True)
        vocab = set(vocabulary(w[0], p.eos, COMPACT).tolist())
        groups = {}
        for name in ("instructions", "math"):
            group = trial["groups"][name]
            if group["input_sha"] != digest(inputs[name]):
                raise ValueError("Changed prompts")
            results = {policy: defaultdict(Counter) for policy in policies}
            for i, case in enumerate(inputs[name]):
                ids = sequence(group["rows"]["quick4"][i])
                records = replay(p, case["prompt"], ids)
                for policy, depth in zip(policies, (15, 31), strict=True):
                    row = group["rows"][policy][i]
                    if row["index"] != case["index"] or sequence(row) != ids:
                        raise ValueError("Both drafters must use the same decision stream")
                    observe(results[policy], row, depth, records, vocab, category)
            print(name, {k: dict(r["totals"]) for k, r in results.items()})
            groups[name] = results
        out = {
            "scope": "All decisions after prefill on the primary requests. Separate copies, final decisions and maximum depth. Probability refers to the chosen token under the full FP32-output head, before sampling or temperature.",
            "trial_sha": hashlib.sha256(raw).hexdigest(),
            "groups": groups,
        }
        args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    finally:
        p.close()


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument("trial", type=Path)
    run(cli.parse_args())

"""Price ideal draft improvements using the same saved tokens and actual proposal lists."""

from collections import Counter

import torch

from benchmarks.forktree.native import WIDTH
from benchmarks.pctree.markov import DEPTH


def rank(scores, ids, target):
    """One-based rank with ties in shortlist order. Zero means missing."""
    found = ids == target[..., None]
    idx = found.int().argmax(-1, keepdim=True)
    pos = torch.arange(ids.size(-1), device=ids.device)
    cutoff = scores.gather(-1, idx)
    above = (scores > cutoff) | ((scores == cutoff) & (pos < idx))
    return torch.where(found.any(-1), above.sum(-1) + 1, 0)


def ranks(seq, ids, values, weights):
    """Teacher force one parent per depth after recording all live lists.

    The tree computes every parent-child product at once. Here a BF16
    matrix-vector product only reconstructs the relevant row. Its reduction
    order can differ from the live BMM. These ranks are diagnostic only.
    """
    n, depth, _ = ids.shape
    window = seq.unfold(0, depth + 1, 1)[:n]
    left, right = weights
    base = values.float()
    plain = rank(base, ids, window[:, 1:])
    corrected = []
    for i in range(0, n, 16):
        chunk = slice(i, i + 16)
        keys = right[ids[chunk]].flatten(0, 1)
        previous = left[window[chunk, :-1]].flatten(0, 1)
        bias = torch.bmm(keys, previous[..., None]).view_as(values[chunk])
        corrected.append(rank(base[chunk] + bias.float(), ids[chunk], window[chunk, 1:]))
    return plain.tolist(), torch.cat(corrected).tolist()


def count_paths(trace, ranks, *, top=None, rescue=None):
    """Replay hypothetical choices on a fixed stream. Always keep the last target decision."""
    i = passes = 0
    while i < len(trace):
        path, copy = trace[i]
        if copy:
            i += copy
        else:
            room = min(DEPTH, len(trace) - i - 1)
            if rescue is not None:
                # Spend one extra edge exactly where the live path ended.
                end = sum(slot < WIDTH for slot in path)
                if end < room and 0 < ranks[i][end] <= rescue:
                    end += 1
            else:
                end = 0
                while end < room and (top is None or 0 < ranks[i][end] <= top):
                    end += 1
            i += end + 1
        passes += 1
    if i != len(trace):
        raise ValueError("Replay crossed the stop or length limit")
    return passes


class Coverage:
    def __init__(self):
        self.passes = Counter()
        self.misses = Counter()
        self.early = Counter()
        self.steps = 0

    def observe(self, trace, row, seq, ids, values, weights):
        plain, conditioned = ranks(seq, ids, values, weights)
        self.add(trace, row, plain, conditioned, ids.size(-1))

    def add(self, trace, row, plain, conditioned, width):
        self.steps += len(trace)
        self.passes["unconditioned_chain"] += count_paths(trace, plain, top=1)
        self.passes["conditioned_chain"] += count_paths(trace, conditioned, top=1)
        for k in (2, 4, width):
            self.passes[f"perfect_choice_top_{k}"] += count_paths(trace, conditioned, top=k)
            self.passes[f"repair_one_top_{k}"] += count_paths(trace, conditioned, rescue=k)
        self.passes["perfect_15"] += count_paths(trace, conditioned)
        i = 0
        for n in row["block_lengths"]:
            path, copy = trace[i]
            if n != (copy or 1 + sum(slot < WIDTH for slot in path)):
                raise ValueError("Replay no longer follows measured tree")
            if not copy and i + n < len(trace) and n <= DEPTH:
                r = conditioned[i][n - 1]
                if r <= 2:
                    bucket = ("missing", "1", "2")[r]
                elif r <= 8:
                    bucket = "3-4" if r <= 4 else "5-8"
                else:
                    bucket = "9+"
                self.misses[bucket] += 1
                if n == 1:
                    self.early[bucket] += 1
            i += n
        if i != len(trace):
            raise ValueError("Pass trace incomplete")


def profile(items):
    steps = sum(o.steps for o in items)
    passes = sum((o.passes for o in items), Counter())
    return {
        "miss_rank": sum((o.misses for o in items), Counter()),
        "miss_rank_at_first_edge": sum((o.early for o in items), Counter()),
        "hypothetical_passes": passes,
        "hypothetical_decisions_per_pass": {k: steps / count for k, count in passes.items()},
    }

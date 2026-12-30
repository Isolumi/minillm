"""Long-context probe. Split committed KV across blocks and gather each tree path in order.

This changes FP16 rounding and requires its own causal check. It is outside the short
benchmark. Run after comparison.span on the same policy, inputs and capacity.
"""

import copy
import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl

from benchmarks.forktree.diagnostics.causal import predictions
from benchmarks.forktree.kernels import paths as ordered_paths
from minillm.tokenizer import tokenizer

from ..benchmark import (
    POLICIES,
    Engine,
    configure,
    parser,
    prepare_engine,
    uses_spine,
    variant,
)
from ..comparison import span
from ..comparison.protocol import sequence
from ..matrix import FP, Layouts, Matrix, _require

# Each block covers one KV head and its four query heads at all 32 positions.
SPLITS = 32
TILE = 32


@triton.jit
def _prefix(Q, K, V, Start, Tree, A, Stat, S: tl.constexpr, M: tl.constexpr, B: tl.constexpr):
    # Rows from four adjacent query heads share one KV head.
    sp = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.program_id(2) * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    rows = (i // 4) * 32 + 4 * h + i % 4
    end = tl.load(Start).to(tl.int32)
    q = tl.load(Q + rows[:, None] * 128 + d[None, :])
    # Empty splits have zero mass. Use a finite sentinel to avoid -inf - -inf.
    hi = tl.full((M,), -1.0e30, tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    out = tl.full((M, 128), 0.0, tl.float32)
    # Assign full key blocks cyclically. The last 32 through 31+B keys
    # form a position-dependent suffix. Its boundary must depend only on
    # the logical query position, never on the grouping of speculative rows.
    depth = tl.load(Tree + 32 + i // 4).to(tl.int32)
    blocks = (end + depth - 31) // B
    for blk in tl.range(sp, end // B, S):
        tok = blk * B + tl.arange(0, B)
        off = tok[:, None] * 1024 + h * 128 + d[None, :]
        # Each full block we touch has already been committed.
        k = tl.load(K + off)
        v = tl.load(V + off)
        a = tl.dot(q, tl.trans(k))
        a = tl.where(blk < blocks[:, None], a * 0.12751743082459868, -float("inf"))
        mx = tl.maximum(hi, tl.max(a, axis=1))
        p = tl.exp2(a - mx[:, None])
        c = tl.exp2(hi - mx)
        den = den * c + tl.sum(p, axis=1)
        out = tl.dot(p.to(tl.float16), v, out * c[:, None])
        hi = mx
    at = sp * 1024 + rows
    tl.store(Stat + at, hi)
    tl.store(Stat + S * 1024 + at, den)
    tl.store(A + at[:, None] * 128 + d[None, :], out / tl.maximum(den[:, None], 1.0))


@triton.jit
def _suffix(
    Q,
    K,
    V,
    Start,
    Tree,
    Paths,
    A,
    Stat,
    Y,
    S: tl.constexpr,
    B: tl.constexpr,
    CHAIN: tl.constexpr,
):
    rid = tl.program_id(0)
    h = rid // 4 % 8
    i = rid // 32
    pos = tl.load(Start).to(tl.int32)
    j = tl.arange(0, B * 2)
    d = tl.arange(0, 128)
    splits = tl.arange(0, S)
    q = tl.load(Q + rid * 128 + d)
    depth = tl.load(Tree + 32 + i).to(tl.int32)
    start = tl.maximum((pos + depth - 31) // B, 0) * B
    at = start + j
    mask = at <= pos + depth
    if CHAIN:
        ids = at
    else:
        u = tl.load(Paths + i * 32 + at - pos, mask & (at >= pos), 0)
        ids = tl.where(at < pos, at, pos + u)
    offs = ids[:, None] * 1024 + 128 * h + d[None, :]
    k = tl.load(K + offs, mask[:, None], 0.0)
    v = tl.load(V + offs, mask[:, None], 0.0)
    # The tail uses FP32 and the same logical order for a tree or a chain.
    a = tl.sum(q[None, :].to(tl.float32) * k.to(tl.float32), axis=1) * 0.12751743082459868
    a = tl.where(mask, a, -1.0e30)
    addr = splits * 1024 + rid
    first = tl.load(Stat + addr)
    z = tl.load(Stat + S * 1024 + addr)
    mx = tl.maximum(tl.max(first, 0), tl.max(a, 0))
    p = tl.exp2(a - mx)
    c = tl.exp2(first - mx)
    den = tl.sum(p, 0) + tl.sum(c * z, 0)
    old = tl.load(A + addr[:, None] * 128 + d[None, :])
    total = tl.sum(old * (c * z)[:, None], 0) + tl.sum(p[:, None] * v.to(tl.float32), 0)
    tl.store(Y + rid * 128 + d, total / den)


@triton.jit
def _draft_parts(Q, K, V, Starts, Partial, Lse, S: tl.constexpr, M: tl.constexpr, T: tl.constexpr):
    # At each position, four query heads share a KV head.
    i = tl.arange(0, M)
    s = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    idx = i // 4 * 32 + h * 4 + i % 4
    last = tl.load(Starts).to(tl.int32)
    q = tl.load(Q + idx[:, None] * 128 + d[None, :])
    acc = tl.full((M, 128), 0.0, tl.float32)
    mx = tl.full((M,), -1e30, tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    n = last + 32
    hi = tl.cdiv(n, T)
    # The last block can extend past the current graph's populated KV.
    # Clamp before the load. A masked-out NaN in V could poison the dot.
    for b in tl.range(s, hi, S):
        key = b * T + tl.arange(0, T)
        off = tl.minimum(key, n - 1)[:, None] * 1024 + h * 128 + d[None, :]
        k = tl.load(K + off)
        v = tl.load(V + off)
        scores = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        scores = tl.where(key[None, :] <= last + i[:, None] // 4, scores, -float("inf"))
        m = tl.maximum(mx, tl.max(scores, axis=1))
        w = tl.exp2(scores - m[:, None])
        r = tl.exp2(mx - m)
        den = den * r + tl.sum(w, 1)
        acc = tl.dot(w.to(tl.bfloat16), v, acc * r[:, None])
        mx = m
    at = s * 1024 + idx
    tl.store(Partial + at[:, None] * 128 + d[None, :], acc / tl.maximum(den[:, None], 1.0))
    tl.store(Lse + at, tl.where(den > 0, mx + tl.log2(den), -1e30))


@triton.jit
def _draft_merge(Partial, Lse, Y, S: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, 128)
    sp = tl.arange(0, S)
    off = sp * 1024 + row
    l = tl.load(Lse + off)
    out = tl.load(Partial + off[:, None] * 128 + d[None, :])
    w = tl.exp2(l - tl.max(l, 0))
    tl.store(Y + row * 128 + d, tl.sum(out * w[:, None], axis=0) / tl.sum(w, axis=0))


class Scratch:
    """All layers reuse this storage on the same stream."""

    def __init__(self):
        self.parts = torch.empty((SPLITS, 1024, 128), device="cuda", dtype=FP)
        self.stats = torch.empty((2, SPLITS, 1024), device="cuda", dtype=torch.float32)
        self.output = torch.empty((32, 4096), device="cuda", dtype=FP)

    def draft(self, q, cache, pos, *, causal):
        """Split DSpine's causal search across the prefix, retaining all 32 query rows."""
        if not causal:
            raise ValueError("The split draft expects causal DSpine attention")
        _require(q, (1, 32, 32, 128), (torch.bfloat16,))
        _require(pos, (32,), (torch.long,))
        n = cache.keys.size(0)
        if not 32 <= n <= 32768:
            raise ValueError("Invalid KV capacity")
        for t in (cache.keys, cache.values):
            _require(t, (n, 8, 128), (torch.bfloat16,))
        out = torch.empty_like(q)
        lse = self.stats[0]
        _draft_parts[(SPLITS, 8)](
            q,
            cache.keys,
            cache.values,
            pos,
            self.parts,
            lse,
            SPLITS,
            128,
            TILE,
            num_warps=4,
            num_stages=2,
        )
        _draft_merge[(1024,)](self.parts, lse, out, SPLITS, num_warps=4, num_stages=1)
        return out

    def apply(self, q, cache, pos, tree, paths):
        _require(q, (1, 32, 32, 128), (FP,))
        _require(pos, (32,), (torch.long,))
        _require(tree, (3, 32), (torch.long,))
        if paths is not None:
            _require(paths, (32, 32), (torch.int32,))
        length = cache.keys.size(0)
        if not 32 <= length <= 32768:
            raise ValueError("Invalid KV capacity")
        for t in (cache.keys, cache.values):
            _require(t, (length, 8, 128), (FP,))
        args = (q, cache.keys, cache.values, pos, tree)
        _prefix[(SPLITS, 8, 1)](
            *args, self.parts, self.stats, SPLITS, 128, TILE, num_warps=4, num_stages=2
        )
        _suffix[(1024,)](
            *args,
            paths,
            self.parts,
            self.stats,
            self.output,
            SPLITS,
            TILE,
            paths is None,
            num_warps=4,
            num_stages=1,
        )
        return self.output


@dataclass
class Projection:
    projection: Matrix
    scratch: Scratch

    def streamed(self, *, parallel):
        return Projection(self.projection.streamed(parallel=parallel), self.scratch)

    @property
    def w(self):
        return self.projection.w

    def compact_scales(self, layouts=None):
        self.projection.compact_scales(layouts)

    def stage_verifier(self):
        # The split kernels replace attention, but the output projection
        # still uses the selected verifier's packed weights and schedule.
        self.projection.stage_verifier()

    def match_paths(self, tree, pos):
        # Split attention assigns blocks to individual queries. It needs
        # logical ancestors even when its paired control precomputes addresses.
        return ordered_paths(tree)

    def attend(self, q, cache, pos, tree, paths, *, paired=False):
        return self.projection.project(self.scratch.apply(q, cache, pos, tree, paths))


def check(probe, tok, control, current, data):
    groups = {}
    for g, rows in data.items():
        a = control["groups"][g]
        b = current["groups"][g]
        stats = {
            name: span.stats(tok, g, batch, rows, current["capacity"])
            for name, batch in (("paired", a), ("split", b))
        }
        identical = decisions = 0
        for case, old, new in zip(rows, a["runs"]["128"], b["runs"]["128"], strict=True):
            ids = sequence(new)
            if predictions(probe, case["prompt"], ids) != ids:
                raise ValueError(
                    f"Split attention disagrees with causal replay in {g} at {case['index']}"
                )
            identical += int(sequence(old) == ids)
            decisions += len(ids)
        groups[g] = dict(
            **stats,
            requests=len(rows),
            input_sha=b["input_sha"],
            causal_matches=decisions,
            equal_replies=identical,
        )
    return groups


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local:
        raise ValueError("Use calibrated weights and a new output path")
    raw = args.paired.read_bytes()
    control = json.loads(raw)
    name = control["policy"]
    if (
        name not in POLICIES
        or (name != "quick4" and not uses_spine(name))
        or control["configuration"] != POLICIES[name]
    ):
        raise ValueError("Expected a matching long-context trial")
    capacity = control["capacity"]
    length = capacity - max(span.LIMITS)
    if length not in span.BUDGETS:
        raise ValueError("Invalid prompt budget")
    data = span.inputs(args.model, length)
    if set(control["groups"]) != set(data):
        raise ValueError("Expected an identical set of lengths")
    args.policies = [name]
    base, w = prepare_engine(args, engine=partial(Engine, capacity=capacity))
    try:
        # The causal replay can share immutable layouts with the timed trial.
        base.layouts = Layouts()
        if uses_spine(name):
            base.depth.layouts = base.layouts
        scratch = Scratch()
        for b in base.target_blocks:
            b.out = Projection(b.out, scratch)
        p = variant(base, w, name, args.pctree)
        current = span.measure(
            data,
            p.generate,
            name,
            {**POLICIES[name], "splits": SPLITS, "tile": TILE},
            capacity,
        )
        probe = copy.copy(base)
        configure(probe, name, draft=False)
        probe.capture(ordered=False, fast_context=True)
        groups = check(probe, tokenizer(args.model), control, current, data)
        result = {
            "scope": "One independent run of the cold lookup workload. All 128-limit replies checked against the same split computation on contiguous causal chunks. Attention rounding differs from the paired control.",
            "policy": name,
            "configuration": current["configuration"],
            "capacity": capacity,
            "paired_sha256": hashlib.sha256(raw).hexdigest(),
            "groups": groups,
        }
        with args.out.open("x") as dest:
            json.dump(result, dest, allow_nan=False, indent=2)
            dest.write("\n")
    finally:
        base.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--paired", type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

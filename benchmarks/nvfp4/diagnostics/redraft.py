"""Extend DSpine proposals using provisional NVFP4 passes before dense FP16.

A PivotDraft-inspired experiment (https://arxiv.org/abs/2612.18073). Only
the 32-row FP16 model decides what is emitted. Check all output IDs and
stops against a direct FP16 tree with the same shape and prompt processing.
"""

import copy
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from benchmarks.forktree import kernels
from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.engine import HERE, Cache, Layer
from benchmarks.forktree.native import WIDTH
from benchmarks.forktree.prepare import verify_target
from benchmarks.pctree.prepare import prepare as prepare_dspark

from .. import benchmark as bm
from .. import calibration, first, output, runtime, spine
from ..engine import Block, Engine
from ..matrix import Matrix, library
from ..output import load_output
from .fp16 import Half
from .trees import check_results

PROPOSAL = "prompt_tiles4"
# Cumulative limits relative to the unverified root. Leave space for the
# endpoint and its children. The last accepted token becomes the new root.
PLANS = {"halfspine": (), "fused": (), "once": (19,), "twice": (13, 25), "guarded": (13, 25)}
GUARDS = 3
MARGIN = 0.5


@triton.jit
def _join(Root, First, Second, Tail, SrcParents, Tree, Parents, TWO: tl.constexpr):
    # Each result is [count, decision 1, ..., decision count, ...]. A decision
    # predicts the token *after* its source. Tail[0] already holds the endpoint.
    i = tl.arange(0, 32)
    n = tl.load(First)
    tokens = tl.where(i == 0, tl.load(Root), tl.load(First + i).to(tl.int64))
    if TWO:
        length = n + tl.load(Second)
        after = tl.load(Second + tl.maximum(0, i - n)).to(tl.int64)
        tokens = tl.where(i > n, after, tokens)
    else:
        length = n

    # DSpine emits parents before children. Its first 32-length nodes form
    # a valid subtree. Every node there can see the whole provisional chain.
    j = tl.maximum(0, i - length)
    value = tl.load(Tail + j)
    depth = tl.load(Tail + 32 + j)
    bits = tl.load(Tail + 64 + j)
    parent = tl.load(SrcParents + j)
    one = tl.full((32,), 1, tl.int64)
    chain = (one << (i + 1)) - 1
    subtree = (bits << length) | ((one << length) - 1)
    prefix = i < length
    tl.store(Tree + i, tl.where(prefix, tokens, value))
    tl.store(Tree + 32 + i, tl.where(prefix, i, depth + length))
    tl.store(Tree + 64 + i, tl.where(prefix, chain, subtree))
    tl.store(Parents + i, tl.where(prefix, i - 1, parent + length))


@triton.jit
def _two_best(Scores, Ids, Choice, Alternates, K: tl.constexpr):
    row = tl.program_id(0)
    offsets = row * K + tl.arange(0, K)
    scores = tl.load(Scores + offsets).to(tl.float32)
    ids = tl.load(Ids + offsets)
    # Break ties in both ranks by the smallest original vocabulary ID.
    best = tl.max(scores, 0)
    winner = tl.min(tl.where(scores == best, ids, 151936), 0)
    second = tl.max(tl.where(ids != winner, scores, -float("inf")), 0)
    runner_up = tl.min(tl.where((ids != winner) & (scores == second), ids, 151936), 0)
    tl.store(Choice + row, winner)
    tl.store(Alternates + row, best - second)
    tl.store(Alternates + 32 + row, runner_up)


@triton.jit
def _guard(First, Second, A, B, Tree, Parents, COUNT: tl.constexpr, GAP: tl.constexpr):
    # Word 34 of each commit is the bitmap of accepted *source* slots.
    # A prefix sum maps those slots to parents on the provisional chain.
    i = tl.arange(0, 64)
    j = i % 32
    mask = tl.where(i < 32, tl.load(First + 34), tl.load(Second + 34)).to(tl.uint32)
    keep = ((mask >> j) & 1).to(tl.int32)
    parent = tl.cumsum(keep, axis=0) - 1
    length = tl.sum(keep, 0)
    margin = tl.where(i < 32, tl.load(A + j), tl.load(B + j))
    token = tl.where(i < 32, tl.load(A + 32 + j), tl.load(B + 32 + j)).to(tl.int32)
    gap = tl.where(keep != 0, margin, float("inf"))
    # Replace leaves from the end, preserving the provisional endpoint.
    # Each alternate sees only its own preceding chain and itself.
    for t in tl.static_range(COUNT):
        slot = 31 - t
        minimum = tl.min(gap, 0)
        chosen = tl.min(tl.where(gap == minimum, i, 64), 0)
        write = (i == chosen) & (gap <= GAP) & (length < slot)
        one = tl.full((64,), 1, tl.int64)
        ancestors = (one << (parent + 1)) - 1
        offset = slot + 0 * i
        tl.store(Tree + offset, token, mask=write)
        tl.store(Tree + 32 + offset, parent + 1, mask=write)
        tl.store(Tree + 64 + offset, ancestors | (one << slot), mask=write)
        tl.store(Parents + offset, parent, mask=write)
        gap = tl.where(i == chosen, float("inf"), gap)


def _search(p, work):
    cfg = bm.POLICIES[PROPOSAL]
    return spine.Tree(
        p,
        work,
        costs=cfg["tree_prices"],
        pair_bonus=cfg["pair_bonus"],
        parallel_prices=cfg["parallel_prices"],
    )


class Preview(Engine):
    """Borrow the frozen weights and KV storage. Own the provisional cursors."""

    def __init__(self, target, lib, work):
        # Do not load a second checkpoint or allocate a second prefix.
        vars(self).update(vars(target))
        self.buf = target.buf.clone()
        self.pos = target.pos.clone()
        self.lengths = target.lengths.clone()
        self.tree = target.tree.clone()
        self.search = _search(self, work)
        self.layers = []
        self.target_blocks = []
        # Construct FP8 metadata one layer at a time to check calibration
        # scales. The actual preview matmuls use the calibrated NVFP4 files.
        scales = torch.tensor(json.loads((HERE / "scales.json").read_bytes()), device="cuda")
        for i, ((weights, _), scale) in enumerate(zip(target.layers, scales, strict=True)):
            layer = Layer.pack(weights, self.cache[2 * i : 2 * i + 2], scale)
            self.target_blocks.append(
                Block(
                    *(Matrix._calibration_buffer(lib, getattr(layer, k)) for k in calibration.NAMES)
                )
            )
            layer.qkv = layer.out = layer.gate_up = layer.down = None
            self.layers.append(layer)
        calibration.load_calibration(work, self.target_blocks)
        self.first_target = first.build(
            self.embedding, self.target_blocks[0].qkv, self.layers[0].before
        )
        rank = bm.POLICIES[PROPOSAL]["output_rank"]
        self.bases = {rank: load_output(lib, self.head, work, buckets=True)}
        self.head4 = self.bases[rank][1]
        self.prompt_tiles = None
        # There is no NVFP4 prefill. Both models already share the fitted draft.
        bm.configure(self, PROPOSAL, draft=False, graph_factory=lambda *_: None)
        self.draft4 = self.ordered = self.fast_context = True
        self.device_search = True
        self.alternates = torch.empty((2, WIDTH), dtype=torch.float32, device="cuda")

    def _verify_scores(self, last):
        if not self.guards:
            return super()._verify_scores(last)
        # Same bucket shortlist and FP16 dot products as output.choose.
        features, matrix, _ = self.basis
        approx = matrix.project(self._shortlist_input(last, features))[0]
        ids = output.bucket_ids(approx)
        rows, k = ids.shape
        scores = torch.empty_like(ids, dtype=last.dtype)
        result = torch.empty(rows, device=last.device, dtype=torch.long)
        output._dot_candidates[(rows * k,)](last, self.head, ids, scores, k, num_warps=4)
        _two_best[(rows,)](scores, ids, result, self.alternates, k, num_warps=1)
        return result

    def start(self, target):
        self.guards = target.guards
        self.pos.copy_(target.pos)
        self.buf.copy_(target.buf)
        self.lengths.copy_(target.lengths)
        self.search.pairs.copy_(target.search.pairs)
        self.search.result.copy_(target.search.result)


class Redraft(Half):
    def _load_draft(self):
        # Install the DSpine weights directly, as in runtime._Target.
        self.draft_head4 = None

    def _decode_qkv(self, a, sa, rot, slots, keys, values):
        if not self.fuse_kv:
            return super()._decode_qkv(a, sa, rot, slots, keys, values)
        # Preserve the reduction order of the three FP16 products. Fuse
        # just the Q/K normalization, rotary embedding and cache writes.
        z = torch.cat([F.linear(a, sa[k + "_proj.weight"]) for k in "qkv"], -1)
        return kernels.qkv(z, sa, rot, slots, Cache(keys, values))

    def _draft(self):
        if not self.caps:
            return super()._draft()
        q = self.preview
        q.start(self)
        start = self.pos[:1].int()
        for i, cap in enumerate(self.caps):
            q.search.limit.copy_(torch.minimum(start + cap, self.search.limit))
            q._draft()
            # This commits to q's temporary cursors only. Even at the output
            # cap, the accept kernel advances the root by one. The last draft
            # can use the 32 scratch positions reserved past the context limit.
            q._verify()
            if i == 0:
                self.first_result.copy_(q.search.result)
                if self.guards:
                    self.first_alternates.copy_(q.alternates)
        q._draft()
        _join[(1,)](
            self.buf,
            self.first_result,
            q.search.result,
            q.tree,
            q.search.parents,
            self.tree,
            self.search.parents,
            TWO=len(self.caps) == 2,
            num_warps=1,
        )
        if self.guards:
            _guard[(1,)](
                self.first_result,
                q.search.result,
                self.first_alternates,
                q.alternates,
                self.tree,
                self.search.parents,
                COUNT=GUARDS,
                GAP=MARGIN,
                num_warps=2,
            )
        # Half._verify overwrites every candidate row it reads before moving
        # the real cursor. Anything past those 32 slots stays outside the prefix.


def build(base, vocab, work):
    cfg = bm.POLICIES[PROPOSAL]
    lib = library(work)
    runtime._draft_vocab(base, vocab)
    p = spine.install(base, work, lib=lib)
    p.first_draft = first.build(p.embedding, p.draft_blocks[0].qkv, p.dlayers[0].before)
    fitted = p.spine.corrected(p, work / "masks.safetensors", learn_masks=True)
    p.spine = fitted.fp8_bridge(p)
    p.spine.pooled = cfg["buckets"] == spine.POOLS
    p.cached_inputs = cfg["first_qkv"]
    p.fuse_draft = cfg["fuse_draft"]
    p.exclude_draft_stops = cfg["exclude_draft_stops"]
    p.draft4 = True
    bm.stream_draft(p, cfg)
    base.dhead = p.dhead = p.cross = None
    for layer in p.dlayers:
        layer.qkv = layer.out = layer.gate_up = layer.down = None
    p.preview = Preview(p, lib, work)
    p.first_alternates = torch.empty_like(p.preview.alternates)
    p.first_result = torch.empty_like(p.preview.search.result)
    torch.cuda.empty_cache()
    return p


def capture(base, work, name):
    p = copy.copy(base)
    p.caps = PLANS[name]
    p.fuse_kv = name != "halfspine"
    p.guards = name == "guarded"
    p.capture(ordered=True, fast_context=True, search=_search(p, work))
    return p


@torch.inference_mode()
def run(args):
    if args.local:
        raise ValueError("Redrafting needs calibrated preview weights")
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(5090)
    verify_target(args.model)
    vocab = prepare_dspark(args.pctree, offline=True)
    base = Redraft(args.fork, args.model)
    try:
        p = build(base, vocab, args.work)
        runs = {name: capture(p, args.work, name) for name in PLANS}
        info = {
            "nvfp4_sha": bm.source_sha(),
            "redraft_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "native_sha": hashlib.sha256((args.work / "nvfp4.so").read_bytes()).hexdigest(),
            "calibration_sha": hashlib.sha256(
                (args.work / "calibration/manifest.json").read_bytes()
            ).hexdigest(),
            "basis_sha": p.preview.basis[2],
            "masks_sha": p.spine.bridge_sha,
            "proposal_settings": bm.POLICIES[PROPOSAL],
        }
        evaluate(
            {name: q.generate for name, q in runs.items()},
            args.suite,
            cases(args.fork, args.model),
            args.offset,
            args.out,
            policies={
                name: {
                    "target": "FP16",
                    "head": "dense FP16",
                    "rows": WIDTH,
                    "proposal": PROPOSAL,
                    "preview_caps": q.caps,
                    "fused_kv": q.fuse_kv,
                    "guard_leaves": GUARDS if q.guards else 0,
                    "guard_max_gap": MARGIN if q.guards else None,
                }
                for name, q in runs.items()
            },
            extra_metadata=info,
        )
        check_results(json.loads(args.out.read_bytes()), "halfspine")
        print(
            "Matched every FP16 tree reply and stop. Peak GiB",
            torch.cuda.max_memory_allocated() / 2**30,
        )
    finally:
        base.close()


if __name__ == "__main__":
    cli = bm.parser(__doc__)
    cli.add_argument("--suite", choices=("dev", "mix", "reserve"), default="mix")
    cli.add_argument("--offset", type=int, default=0)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

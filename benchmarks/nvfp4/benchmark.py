"""Interleave FP8 and NVFP4 on the same DSpark trees and Qwen checkpoint."""

import argparse
import copy
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import SUITES, evaluate
from benchmarks.forktree.data import WORK as FORK
from benchmarks.forktree.data import cases
from benchmarks.forktree.prepare import prepare as prepare_fork
from benchmarks.forktree.prepare import verify_target
from benchmarks.pctree.benchmark import SETTINGS, capture
from benchmarks.pctree.benchmark import source_sha as pctree_sha
from benchmarks.pctree.markov import install
from benchmarks.pctree.parallel import library as planner
from benchmarks.pctree.prepare import WORK as PCTREE
from benchmarks.pctree.prepare import prepare
from minillm.tokenizer import DEFAULT_MODEL

from . import first, spine
from .engine import Engine
from .matrix import Layouts, library
from .output import BUCKETS as OUTPUT_BUCKETS
from .output import KEEP as OUTPUT_KEEP
from .output import RANK, TILED_RANK, load_output, load_proposal
from .prefill import PromptGraphs
from .prompt_plans import LAST, LONGEST, Plans
from .prompt_tiles import Tiles
from .search import BUCKETS, SHORTLIST, BucketSearch

HERE = Path(__file__).resolve().parent
WORK = Path("benchmarks/runs/nvfp4")
CONTROL = "compact"


# Each row states the incremental changes from its parent.
def policy(base, **settings):
    return {**base, **settings}


def control(target, draft):
    return policy(
        SETTINGS[CONTROL],
        target_nvfp4=target,
        draft_nvfp4=draft,
        calibrated=target,
        **({"shortlist": SHORTLIST, "buckets": BUCKETS} if draft else {}),
    )


POLICIES = {
    CONTROL: control(False, False),
    "draft4": control(False, True),
    "target4": control(True, False),
    "both4": control(True, True),
}
POLICIES["stream4"] = policy(
    POLICIES["both4"], defer_residual=True, native_top32=True, evict_weights_first=True
)
POLICIES["rank4"] = policy(POLICIES["stream4"], output_rank=RANK)
POLICIES["tiled4"] = policy(POLICIES["rank4"], attention_warps=4, fused_prefill=True)
POLICIES["bucket4"] = policy(
    POLICIES["tiled4"],
    output_rank=TILED_RANK,
    output_buckets=OUTPUT_BUCKETS,
    output_keep=OUTPUT_KEEP,
)
POLICIES["fused4"] = policy(
    POLICIES["bucket4"], paired_attention=True, fused_mlp=True, parallel_reduction=True
)
POLICIES["light4"] = policy(POLICIES["fused4"], proposal_rank=1280, rescore=True)
POLICIES["planned4"] = policy(POLICIES["fused4"], prompt_plans=True)
POLICIES["tuned4"] = policy(POLICIES["light4"], prompt_plans=True)
POLICIES["first4"] = policy(POLICIES["tuned4"], reduced_first=True)
POLICIES["quick4"] = policy(POLICIES["first4"], prompt_gate=32)
POLICIES["spine4"] = policy(
    POLICIES["quick4"],
    draft=spine.MODEL,
    revision=spine.REVISION,
    kind="spine",
    bridge_rms_dtype="float32",
    draft_depth=spine.DEPTH,
    shortlist=spine.SHORTLIST,
    buckets=spine.BUCKETS,
    proposal_rank=spine.RANK,
    vocabulary_source=POLICIES["quick4"]["draft"],
)
for name, adaptive in (("fixed4", False), ("adaptive4", True)):
    POLICIES[name] = policy(
        POLICIES["spine4"],
        temperature=None,
        tree_prices=spine.prices(adaptive=adaptive),
        previous_pass_cutoff=8 if adaptive else None,
    )

POLICIES["fused_draft4"] = policy(POLICIES["adaptive4"], fuse_draft=True)
POLICIES["packed4"] = policy(POLICIES["fused_draft4"], compact_scales=True)
POLICIES["lean4"] = policy(POLICIES["packed4"], share_ancestors=True)
POLICIES["stripe4"] = policy(POLICIES["lean4"], stripe_down=True)
POLICIES["ahead4"] = policy(POLICIES["stripe4"], prefetch_gate=True)
POLICIES["rotary4"] = policy(POLICIES["ahead4"], native_rotary=True)
POLICIES["prefix4"] = policy(POLICIES["rotary4"], prefix_tiles=True)
POLICIES["nonterminal4"] = policy(POLICIES["prefix4"], exclude_draft_stops=True)
POLICIES["draft_mlp4"] = policy(POLICIES["nonterminal4"], compact_draft_mlp=True)
POLICIES["bridge4"] = policy(POLICIES["draft_mlp4"], fit_bridge=True)
POLICIES["preview4"] = policy(POLICIES["bridge4"], prefetch_output=True)
POLICIES["qkv4"] = policy(POLICIES["preview4"], prefetch_qkv=True)
POLICIES["extended4"] = policy(POLICIES["qkv4"], prompt_last=LONGEST)
POLICIES["recycle4"] = policy(POLICIES["qkv4"], pair_bonus=3.0)
POLICIES["parallel4"] = policy(POLICIES["recycle4"], parallel_prices=True)
POLICIES["fp8_bridge4"] = policy(POLICIES["parallel4"], fp8_bridge=True)
POLICIES["prompt_graph4"] = policy(POLICIES["fp8_bridge4"], prompt_graphs=[16, LAST])
POLICIES["token_table4"] = policy(POLICIES["prompt_graph4"], first_qkv=True)
POLICIES["mask4"] = policy(POLICIES["token_table4"], learn_masks=True)
POLICIES["pool4"] = policy(POLICIES["mask4"], buckets=spine.POOLS)
POLICIES["staged4"] = policy(POLICIES["pool4"], overlap_verifier=True)
POLICIES["staged_draft4"] = policy(POLICIES["staged4"], overlap_draft=True)
POLICIES["sender4"] = policy(POLICIES["staged_draft4"], fused_messages=True)
POLICIES["paired4"] = policy(POLICIES["sender4"], match_rows=True)
POLICIES["draft_tiles4"] = policy(POLICIES["paired4"], pack_draft_attention=True)
POLICIES["concurrent4"] = policy(POLICIES["draft_tiles4"], overlap_context=True)
POLICIES["retimed4"] = policy(POLICIES["concurrent4"], retime_qkv=True, overlap_prompt=True)
POLICIES["prompt_tiles4"] = policy(POLICIES["retimed4"], prompt_tiles=True)


def uses_spine(name):
    return POLICIES[name].get("kind") == "spine"


MODES = {name: (cfg["target_nvfp4"], cfg["draft_nvfp4"]) for name, cfg in POLICIES.items()}


def source_sha():
    h = hashlib.sha256()
    for path in sorted(HERE.iterdir()):
        if path.suffix in (".py", ".cu", ".cuh", ".sh") and path.name != "report.py":
            h.update(path.name.encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def prepare_engine(args, *, engine=Engine, draft=True):
    # These offline integrity checks cover independent files. Finish them
    # all before constructing the model or loading any GPU kernels.
    with ThreadPoolExecutor(max_workers=2) as workers:
        fork = workers.submit(prepare_fork, args.fork, offline=True)
        pctree = workers.submit(prepare, args.pctree, offline=True)
        verify_target(args.model)
        fork.result()
        path = pctree.result()
    lib = library(args.work)
    base = engine(args.fork, args.model)
    try:
        p, weights = install(base, path)
        if len(args.policies) > 1:
            # Variants already share the KV cache and run one at a time.
            # Warm up on one stream and reuse scratch across peer graphs.
            # Persistent inputs, search tables and KV live outside the pools.
            p.share_capture_workspace()
        if sum(bool(POLICIES[k].get("compact_scales")) for k in args.policies) > 1:
            # The base matrices are immutable after calibration. Share transformed
            # weights only within this run, leaving per-policy kernel flags separate.
            p.layouts = Layouts()
        if any(MODES[name][0] for name in args.policies):
            p.pack_target(lib, calibration=None if args.local else args.work)
        tables = any(POLICIES[k].get("first_qkv") for k in args.policies)
        if tables:
            p.first_target = first.build(p.embedding, p.target_blocks[0].qkv, p.layers[0].before)
        ranks = {POLICIES[k].get("output_rank") for k in args.policies} - {None}
        if args.local and ranks:
            raise ValueError("A reduced output projection requires calibration")
        p.bases = {
            r: load_output(lib, p.head, args.work, buckets=(r == TILED_RANK)) for r in sorted(ranks)
        }
        if draft and any(MODES[name][1] for name in args.policies):
            p.pack_draft(lib, path, weights)
            if any("proposal_rank" in POLICIES[k] and not uses_spine(k) for k in args.policies):
                p.light = load_proposal(
                    lib, p.head, p.mapping, args.work, POLICIES["light4"]["proposal_rank"]
                )
            p.bucket_planner = planner(args.work, name="bucket.so", shortlist=SHORTLIST)
        if any(POLICIES[k].get("prompt_plans") for k in args.policies):
            last = max(POLICIES[k].get("prompt_last", LAST) for k in args.policies)
            p.plans = Plans(p.products, p.layers[0], last=last)
            if any(POLICIES[k].get("prompt_tiles") for k in args.policies):
                p.prompt_tiles = Tiles(p.plans, p.layers)
        if draft and any(uses_spine(k) for k in args.policies):
            p.depth = spine.install(p, args.work)
            if sum("prompt_graphs" in POLICIES[k] for k in args.policies) > 1:
                p.depth.shared_prompts = {}
            if tables:
                p.depth.first_draft = first.build(
                    p.depth.embedding, p.depth.draft_blocks[0].qkv, p.depth.dlayers[0].before
                )
            if any(POLICIES[k].get("fit_bridge") for k in args.policies):
                p.depth.corrected = p.depth.spine.corrected(
                    p.depth, args.work / "bridge.safetensors"
                )
                if any(POLICIES[k].get("fp8_bridge") for k in args.policies):
                    p.depth.low_bridge = p.depth.corrected.fp8_bridge(p.depth)
            if any(POLICIES[k].get("learn_masks") for k in args.policies):
                fitted = p.depth.spine.corrected(
                    p.depth, args.work / "masks.safetensors", learn_masks=True
                )
                p.depth.masked = fitted.fp8_bridge(p.depth)
            p.depth.priced = {
                k: spine.Tree(
                    p.depth,
                    args.work,
                    costs=POLICIES[k]["tree_prices"],
                    pair_bonus=POLICIES[k].get("pair_bonus", 0.0),
                    parallel_prices=POLICIES[k].get("parallel_prices", False),
                )
                for k in args.policies
                if "tree_prices" in POLICIES[k]
            }
        return p, weights
    except Exception:
        base.close()
        raise


def stream_draft(p, cfg, layouts=None):
    """Use the chosen draft kernels with any verifier precision."""
    p.draft_blocks = [b.streamed(parallel=p.spine is not None) for b in p.draft_blocks]
    if cfg.get("compact_draft_mlp"):
        for block in p.draft_blocks:
            block.gate_up.compact_scales(layouts)
            block.gate_up.prefetch_gate = True
            block.down.compact_scales(layouts)
            if block.down.scale_bits == 6:
                block.down.stripe_down(layouts)
    if cfg.get("fused_messages"):
        p.spine.fuse_messages(p.draft_blocks[0].out.lib)
    if cfg.get("pack_draft_attention"):
        # The projection consumes the tiles directly. A split-attention
        # diagnostic can still select an explicit BF16 attention function.
        p.spine.attention = None
    if cfg.get("overlap_draft"):
        for index, block in enumerate(p.draft_blocks):
            if index:  # The first QKV is cached with the draft mask rows.
                if cfg.get("retime_qkv"):
                    block.qkv.compact_scales(layouts)
                block.qkv.stage_draft()
                if cfg.get("retime_qkv"):
                    block.qkv.retime_qkv()
            for mat in (block.out, block.gate_up, block.down):
                mat.stage_draft()
    p.feature4 = p.feature4.streamed()
    p.context4 = p.context4.streamed()
    if p.draft_head4 is not None:
        p.draft_head4 = p.draft_head4.streamed()


def configure(p, name, *, draft=True, graph_factory=PromptGraphs):
    p.target4 = MODES[name][0]
    cfg = POLICIES[name]
    p.cached_inputs = cfg.get("first_qkv", False)
    p.native_rotary = cfg.get("native_rotary", False)
    p.reduced_first = cfg.get("reduced_first", False)
    p.prompt_gate = cfg.get("prompt_gate", 0)
    p.deferred = cfg.get("defer_residual", False)
    p.prompt_plans = p.plans if cfg.get("prompt_plans") else None
    if cfg.get("prompt_tiles"):
        p.prompt_plans = p.prompt_tiles
    p.prompt_last = cfg.get("prompt_last", LAST)
    p.fused = cfg.get("fused_mlp", False)
    p.fuse_draft = cfg.get("fuse_draft", False)
    p.exclude_draft_stops = cfg.get("exclude_draft_stops", False)
    p.tiled = "attention_warps" in cfg
    p.match_rows = cfg.get("match_rows", False)
    p.use_buckets = "output_buckets" in cfg
    p.basis = p.bases.get(cfg.get("output_rank"))
    p.draft4 = draft and MODES[name][1]
    p.context_stream = torch.cuda.Stream() if p.draft4 and cfg.get("overlap_context") else None
    # Prompt-only diagnostics skip the decode graph but still exercise the
    # same prompt schedule, including the draft KV writes.
    p.prompt_stream = None
    if cfg.get("overlap_prompt"):
        p.prompt_stream = p.context_stream if p.context_stream is not None else torch.cuda.Stream()
    if p.draft4 and cfg.get("learn_masks"):
        p.spine = copy.copy(p.masked)
        p.spine.pooled = cfg["buckets"] == spine.POOLS
    elif p.draft4 and cfg.get("fit_bridge"):
        p.spine = copy.copy(p.low_bridge if cfg.get("fp8_bridge") else p.corrected)
    p.proposal = p.light if p.draft4 and "proposal_rank" in cfg and p.spine is None else None
    if p.deferred:
        layouts = getattr(p, "layouts", None)
        p.target_blocks = [b.streamed(parallel=p.fused) for b in p.target_blocks]
        for block in p.target_blocks:
            if cfg.get("share_ancestors"):
                block.out.share_ancestors = True
            if cfg.get("prefetch_qkv"):
                block.qkv.prefetch_qkv = True
            if cfg.get("prefetch_output"):
                block.qkv.output_bits = block.out.w[0]
            if cfg.get("prefix_tiles"):
                block.out.prefix_tiles = True
            if cfg.get("compact_scales"):
                for mat in (block.qkv, block.out, block.gate_up, block.down):
                    mat.compact_scales(layouts)
            if cfg.get("stripe_down") and block.down.scale_bits == 6:
                block.down.stripe_down(layouts)
            if cfg.get("prefetch_gate"):
                block.gate_up.prefetch_gate = True
            if cfg.get("overlap_verifier"):
                for mat in (block.qkv, block.out, block.gate_up, block.down):
                    mat.stage_verifier()
                if cfg.get("retime_qkv"):
                    block.qkv.retime_qkv()
                # Earlier native builds use the original staged layout. Keep them
                # replayable without ever giving reordered bytes to their kernels.
                if hasattr(block.gate_up.lib, "striped_gate"):
                    block.gate_up.order_mlp(layouts)
                    block.down.order_mlp(layouts)
        p.head4 = p.head4.streamed()
        if p.basis is not None:
            features, head, digest = p.basis
            p.basis = features, head.streamed(), digest
        if p.draft4:
            stream_draft(p, cfg, layouts)
    p.prompt_graphs = graph_factory(p, *cfg["prompt_graphs"]) if cfg.get("prompt_graphs") else None


def capture_spine(p, name):
    p.capture(search=p.priced.get(name, p.spine.search), ordered=True, fast_context=True)


def comparison_graphs(p, first, last):
    """Reuse captures only across serial policy variants of one DSpine engine."""
    shared = getattr(p, "shared_prompts", None)
    if shared is None or p.prompt_stream is not None:
        return PromptGraphs(p, first, last)
    # These variants are shallow copies of the same immutable prompt layers.
    # The capture writes one shared request's positions, token buffer and KV.
    # The first token uses the same output basis even when draft scoring differs.
    key = (
        first,
        last,
        p.prompt_plans,
        p.prompt_last,
        p.prompt_gate,
        p.mask,
        p.reduced_first,
        p.deferred,
        p.use_buckets,
        p.basis[2] if p.basis is not None else None,
        p.pos,
        p.lengths,
        p.buf,
        p.cache,
    )
    if key not in shared:
        shared[key] = PromptGraphs(p, first, last)
    return shared[key]


def variant(engine, weights, name, pctree):
    p = copy.copy(engine.depth if uses_spine(name) else engine)
    configure(p, name, graph_factory=comparison_graphs)
    if p.spine is not None:
        capture_spine(p, name)
        return p
    if not p.draft4:
        return capture(None, p, weights, CONTROL, None, pctree)
    cfg = SETTINGS[CONTROL]
    search = BucketSearch(
        p.products.lib,
        p.bucket_planner,
        weights,
        p.mapping,
        branches=cfg["branches"],
        temperature=cfg["temperature"],
    )
    p.capture(search=search, ordered=True, fast_context=True)
    return p


@torch.inference_mode()
def run(args, *, inputs=None):
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    if len(args.policies) != len(set(args.policies)):
        raise ValueError("Duplicate policy")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    p, weights = prepare_engine(args)
    try:
        runners = {name: variant(p, weights, name, args.pctree).generate for name in args.policies}
        policies = POLICIES
        extra = {}
        if p.plans is not None:
            extra["prompt_plans"] = len(p.plans.handles)
        if hasattr(p, "prompt_tiles"):
            extra["prompt_tiles_sha"] = p.prompt_tiles.signature
            extra["prompt_tiles"] = len(p.prompt_tiles.selected)
        if p.bases:
            extra["basis_sha"] = next(iter(p.bases.values()))[2]
        if any(MODES[k][1] for k in args.policies):
            extra["bucket_sha"] = hashlib.sha256((args.work / "bucket.so").read_bytes()).hexdigest()
        if hasattr(p, "light"):
            extra["proposal_sha"] = p.light[2]
        if hasattr(p, "depth"):
            extra["spine_sha"] = hashlib.sha256((args.work / "spine.so").read_bytes()).hexdigest()
            extra["spine_basis_sha"] = p.depth.spine.signature
            if hasattr(p.depth, "corrected"):
                extra["bridge_sha"] = p.depth.corrected.bridge_sha
            if hasattr(p.depth, "masked"):
                extra["masks_sha"] = p.depth.masked.bridge_sha
        if args.local:
            policies = {k: dict(v, calibrated=False) for k, v in POLICIES.items()}
        elif any(MODES[k][0] for k in args.policies):
            manifest = args.work / "calibration" / "manifest.json"
            extra["calibration_sha"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        evaluate(
            runners,
            args.suite,
            cases(args.fork, args.model, remaining=args.suite == "fresh")
            if inputs is None
            else inputs,
            args.offset,
            args.out,
            groups=None if inputs is None else tuple(inputs),
            policies=policies,
            extra_metadata={
                **extra,
                "pctree_sha": pctree_sha(),
                "nvfp4_sha": source_sha(),
                "native_sha": hashlib.sha256((args.work / "nvfp4.so").read_bytes()).hexdigest(),
            },
        )
    finally:
        p.close()


def parser(doc, *, output=True):
    cli = argparse.ArgumentParser(description=doc)
    cli.add_argument("--fork", type=Path, default=FORK)
    cli.add_argument("--pctree", type=Path, default=PCTREE)
    cli.add_argument("--work", type=Path, default=WORK)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    if output:
        cli.add_argument(
            "--local", action="store_true", help="Use uncalibrated weight scales (diagnostic only)"
        )
        cli.add_argument("--out", type=Path, required=True)
    return cli


def spine_parser(doc):
    cli = parser(doc)
    choices = [name for name in POLICIES if uses_spine(name)]
    cli.add_argument("--policy", choices=choices, default="spine4")
    return cli


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--suite", choices=tuple(SUITES), default="mix")
    cli.add_argument("--policies", nargs="+", choices=tuple(MODES), default=[CONTROL, "both4"])
    cli.add_argument("--offset", type=int, default=0)
    run(cli.parse_args())

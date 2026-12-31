"""Single-request Qwen3-8B runner for the experimental SM120 backend.

Use the same plans, graph capture and greedy generation as the measured policy.
Startup reads prepared local files only. No training data or evaluation prompts
are needed by the server.
"""

import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open

from benchmarks.forktree.native import CONTEXT
from benchmarks.forktree.prepare import verify_target
from benchmarks.pctree.parallel import COMPACT, vocabulary
from benchmarks.pctree.prepare import prepare as prepare_dspark
from minillm.runner import ContextLimitExceeded
from minillm.tokenizer import DEFAULT_MODEL

from . import benchmark as bm
from . import first, prefill, spine
from .diagnostics.grouped import Grouped
from .engine import Engine
from .matrix import library
from .output import load_output
from .prompt_plans import LongPlans, Plans
from .prompt_tiles import Tiles
from .search import interleave

POLICY = "prompt_tiles4"
MAX_CONTEXT = 8192 + 128


class _Target(Engine):
    long_prompt = False

    def _load_draft(self):
        # Install DSpine directly after Qwen. Skip the DFlash control.
        self.draft_head4 = None

    def prefill(self, prompt):
        if not self.long_prompt:
            return super().prefill(prompt)
        # Only the descriptors are request-local. Reuse all buffers, weights
        # and KV, including the token and positions consumed by decode.
        view = copy.copy(self)
        view.prompt_last = len(prompt)
        view.prompt_plans = LongPlans(self.products)
        try:
            ids = torch.tensor([prompt], device="cuda")
            return prefill._prompt(view, ids, fuse=True).item()
        finally:
            view.prompt_plans.close()


def _long_graph(p, work):
    """Share the model and KV across two serial graph captures."""
    q = copy.copy(p)
    q.long_prompt = True
    # Consecutive pairs read the same prefix in groups of eight queries.
    # Keep all four softmax stripes in their original reduction order.
    q.match_rows = False
    attention = Grouped(work, p.target_blocks[0].out.lib, prefetch=True)
    q.target_blocks = []
    for block in p.target_blocks:
        out = copy.copy(block.out)
        out.lib = attention
        q.target_blocks.append(replace(block, out=out))
    bm.capture_spine(q, POLICY)
    return q


def shrink(p):
    """Release unused comparison weights before capturing the decode graphs."""
    if not (p.tiled and p.spine is not None and p.basis and p.target4 and p.draft4 and p.deferred):
        raise ValueError("Expected the fitted DSpine configuration")
    # The scoring path consults head4.lib. Its full-weight projection is
    # unreachable once the reduced basis is installed.
    p.head4 = p.basis[1]
    p.draft_head4 = p.dhead = p.cross = None
    for layer in p.dlayers:
        layer.qkv = layer.out = layer.gate_up = layer.down = None


def _draft_vocab(engine, source):
    # Match the benchmark vocabulary exactly. No DSpark transformer weights
    # or transition predictor are needed to select its vocabulary rows.
    cfg = json.loads((source / "config.json").read_bytes())["dspark_config"]
    engine.features = cfg["target_layer_ids"]
    engine.mask = cfg["mask_token_id"]
    with safe_open(source / "model.safetensors", "pt") as data:
        left = data.get_tensor("markov_head.markov_w1.weight").cuda()
    engine.mapping = interleave(vocabulary(left, engine.eos, COMPACT))


def _load(model, fork, pctree, work, *, mlp="nvfp4", capacity=CONTEXT):
    if mlp not in ("nvfp4", "dual3"):
        raise ValueError("MINILLM_NVFP4_MLP must be nvfp4 or dual3")
    cfg = bm.POLICIES[POLICY]
    required = [
        fork / "forktree.so",
        work / "nvfp4.so",
        work / "spine.so",
        work / "calibration/manifest.json",
        work / "output.safetensors",
        work / "masks.safetensors",
        work / "spine.safetensors",
    ]
    if mlp == "dual3":
        required += [work / "three.so", work / "three-dual/manifest.json"]
    if capacity > CONTEXT:
        required.append(work / "rows.so")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. See benchmarks/nvfp4/REPRODUCE.md for the SM120 build and fits."
            )
    with ThreadPoolExecutor(max_workers=1) as tasks:
        source = tasks.submit(prepare_dspark, pctree, offline=True)
        verify_target(model)
        vocab = source.result()
    lib = library(work)
    # Keep KV plane strides aligned even for a user-specified odd capacity.
    allocated = max(CONTEXT, (capacity + 127) // 128 * 128)
    p = _Target(fork, model, capacity=allocated)
    try:
        _draft_vocab(p, vocab)
        p = spine.install(p, work, lib=lib)
        p.pack_target(lib, calibration=work)
        # The reduced head is used both for the first token and for decode.
        rank = cfg["output_rank"]
        p.bases = {rank: load_output(lib, p.head, work, buckets=True)}
        p.first_target = first.build(p.embedding, p.target_blocks[0].qkv, p.layers[0].before)
        p.first_draft = first.build(p.embedding, p.draft_blocks[0].qkv, p.dlayers[0].before)
        p.plans = Plans(p.products, p.layers[0])
        p.prompt_tiles = Tiles(p.plans, p.layers)
        fitted = p.spine.corrected(p, work / "masks.safetensors", learn_masks=True)
        p.masked = fitted.fp8_bridge(p)
        p.priced = {
            POLICY: spine.Tree(
                p,
                work,
                costs=cfg["tree_prices"],
                pair_bonus=cfg["pair_bonus"],
                parallel_prices=cfg["parallel_prices"],
            )
        }
        if mlp == "dual3":
            from .diagnostics import three

            # The loader checks the refit against the untransformed block
            # scales, then compares the packed MLP with its expanded form.
            blocks = three.load_blocks(p, work, dual=True)
        bm.configure(p, POLICY)
        if mlp == "dual3":
            # Only the decode MLP changes. Keep the FP8 prefill plans intact.
            p.target_blocks = three.select(p, blocks, "all").target_blocks
        shrink(p)
        bm.capture_spine(p, POLICY)
        if capacity > CONTEXT:
            p.long = _long_graph(p, work)
        torch.cuda.empty_cache()
        return p
    except BaseException:
        p.close()
        raise


class NVFP4Runner:
    """InferenceEngine serializes requests and owns the lifetime of this cache."""

    def __init__(self, engine, stream, capacity):
        self.engine = engine
        self.stream = stream
        self.capacity = capacity
        self.eos_ids = frozenset(engine.eos)

    @classmethod
    @torch.inference_mode()
    def from_pretrained(cls, model_path=DEFAULT_MODEL, *, capacity=None):
        capacity = CONTEXT if capacity is None else capacity
        if type(capacity) is not int or not 1 <= capacity <= MAX_CONTEXT:
            raise ValueError(f"NVFP4 context capacity must be between 1 and {MAX_CONTEXT}")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            raise RuntimeError("MiniLLM's NVFP4 backend requires an SM120 GPU")
        fork = Path(os.getenv("MINILLM_FORK_WORK", bm.FORK))
        pctree = Path(os.getenv("MINILLM_PCTREE_WORK", bm.PCTREE))
        work = Path(os.getenv("MINILLM_NVFP4_WORK", bm.WORK))
        # Capture and replay on a non-default stream, including when FastAPI
        # chooses a different worker thread for the next request.
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            engine = _load(
                Path(model_path),
                fork,
                pctree,
                work,
                mlp=os.getenv("MINILLM_NVFP4_MLP", "nvfp4"),
                capacity=capacity,
            )
        return cls(engine, stream, capacity)

    @torch.inference_mode()
    def generate_with_stats(self, prompt, limit):
        if self.engine is None:
            raise RuntimeError("NVFP4 runner is closed")
        if not prompt or limit < 1:
            raise ValueError("Expected a nonempty prompt and a positive output limit")
        if len(prompt) + limit > self.capacity:
            raise ContextLimitExceeded("Prompt and output exceed the configured capacity")
        with torch.cuda.stream(self.stream):
            engine = self.engine.long if len(prompt) >= CONTEXT else self.engine
            return engine.generate(prompt, limit)

    def generate(self, prompt, limit):
        ids, _ = self.generate_with_stats(prompt, limit)
        return ids

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None

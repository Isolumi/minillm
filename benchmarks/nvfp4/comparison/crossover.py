"""Interleave two sets of decoder weights while holding the MiniLLM runtime fixed."""

import copy
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.prepare import verify

from ..benchmark import POLICIES, parser, prepare_engine, variant
from ..diagnostics.layout import mma_tiles, row_major
from .matched import GROUPS, INDEX, WEIGHTS
from .rival import NVREV


def packed(read, layer, sections):
    """Merge QKV or gate/up without changing quantized values."""
    names = [f"model.layers.{layer}.{proj}_proj." for proj, _ in sections]
    alpha = torch.stack([read(key + "weight_scale_2") for key in names])
    if not torch.all(alpha == alpha[0]) or not 0 < alpha[0].item() < float("inf"):
        raise ValueError("Cannot fuse matrices with different scales")
    weights = torch.cat([read(key + "weight") for key in names])
    scales = torch.cat([read(key + "weight_scale").view(torch.uint8) for key in names])
    pair = mma_tiles(weights, scales.view(torch.float8_e4m3fn))
    # Round trip every group, including the scales and both E2M1 zero codes.
    w, s = row_major(*pair)
    if not torch.equal(weights, w) or not torch.equal(scales, s.view(torch.uint8)):
        raise ValueError("Weight layout changed")
    return pair, alpha[0].item()


def nvidia(blocks, path):
    index = json.loads((path / INDEX).read_bytes())["weight_map"]
    converted = []
    if len(blocks) != 36:
        raise ValueError("Expected 36 Qwen3-8B blocks")
    with ExitStack() as stack:
        shards = {}
        for name, digest in WEIGHTS.items():
            verify(path / name, digest)
            shards[name] = stack.enter_context(safe_open(path / name, framework="pt"))

        def read(key):
            return shards[index[key]].get_tensor(key)

        for i, original in enumerate(blocks):
            block = copy.copy(original)
            for name, group in GROUPS.items():
                mat = copy.copy(getattr(original, name))
                pair, mat.weight_scale = packed(read, i, group)
                for w, v in zip(mat.w, pair, strict=True):
                    if w.shape != v.shape or w.dtype != v.dtype:
                        raise ValueError("Incompatible packed matrix")
                mat.w = tuple(t.cuda() for t in pair)
                setattr(block, name, mat)
            converted.append(block)
    return converted


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    args.policies = [args.policy]
    engine, weights = prepare_engine(args)
    try:
        other = copy.copy(engine)
        other.target_blocks = nvidia(engine.target_blocks, args.path / "nv_kv16")
        if args.policy == "spine4":
            other.depth = copy.copy(engine.depth)
            other.depth.target_blocks = other.target_blocks
        name = args.policy + "_nvidia"
        ours = variant(engine, weights, args.policy, args.pctree)
        theirs = variant(other, weights, args.policy, args.pctree)
        evaluate(
            {args.policy: ours.generate, name: theirs.generate},
            args.suite,
            cases(args.fork, args.model),
            args.offset,
            args.out,
            policies={
                args.policy: POLICIES[args.policy],
                name: {**POLICIES[args.policy], "calibrated": False, "decoder_revision": NVREV},
            },
        )
    finally:
        engine.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--policy", choices=["quick4", "spine4"], required=True)
    cli.add_argument("--suite", choices=["dev", "mix"], default="mix")
    cli.add_argument("--offset", type=int, default=0)
    run(cli.parse_args())

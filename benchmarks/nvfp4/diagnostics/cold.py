"""Measure long prompts with the decode graphs fixed across prefill choices."""

import copy
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import predictions
from benchmarks.forktree.engine import CONTEXT, REQUEST
from minillm.tokenizer import tokenizer

from ..benchmark import (
    POLICIES,
    Engine,
    capture_spine,
    configure,
    prepare_engine,
    spine_parser,
)
from ..comparison import paired, span
from ..comparison.protocol import sequence
from ..matrix import Layouts
from ..prefill import prefill
from . import prefill4, prompt_int8, storage
from .grouped import Grouped
from .split import Scratch


def configure_prompt(args, engine, peaks, attention):
    if args.projections == "fp8" and not args.last_only:
        return None
    if args.projections != "nvfp4":
        return storage.layers(args, engine, peaks, attention)
    # At 8K the additional copy of the prefill weights would exceed the card's
    # memory. All 36 layers now use a repacked copy of the calibrated weights.
    # Retain the original layer norms and caches used in both passes.
    encode = prefill4.packer(args.work)
    torch.cuda.synchronize()
    for layer in engine.layers:
        layer.qkv = layer.out = layer.gate_up = layer.down = None
    torch.cuda.empty_cache()
    return {
        i: prefill4.PackedLayer(encode, block, peaks, i, attention=attention)
        for i, block in enumerate(engine.target_blocks)
    }


def linear_replay(p, original, packed, attention):
    """Capture the ordinary, contiguous verifier without sampling or a tree commit."""
    probe = copy.copy(p)
    probe.target_blocks = [copy.copy(m) for m in p.target_blocks]
    for block, source in zip(probe.target_blocks, original.target_blocks, strict=True):
        block.out = copy.copy(block.out)
        block.out.lib = source.out.lib
    probe.prefill = partial(prefill, probe, packed=packed, attention=attention)
    probe.ordered = probe.device_search = False
    for _ in range(2):
        probe._copy_plan(probe.prefill(REQUEST["ids"]), [])
        probe._verify()
    probe.target_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(probe.target_graph, stream=torch.cuda.current_stream()):
        probe._verify()
    return probe


@torch.inference_mode()
def run(args):
    if args.local or args.out.exists() or args.extra_queries < 1:
        raise ValueError("Use calibrated weights, at least one query and a new output path")
    if not POLICIES[args.policy].get("prefix_tiles"):
        raise ValueError("Expected a DSpine policy with the paired prefix kernel")
    args.policies = [args.policy]
    capacity = max(CONTEXT, args.longest + max(span.LIMITS))
    data = span.dataset(args)
    peaks = {}
    if args.last_only and args.projections not in ("fp8", "fp8_half"):
        raise ValueError("Last-row prefill needs FP8 projections")
    if args.projections in ("nvfp4", "mlp"):
        peaks = prefill4.ranges(args, cases(args.fork, args.model))
    base, _ = prepare_engine(args, engine=partial(Engine, capacity=capacity))
    try:
        p = copy.copy(base.depth)
        p.layouts = Layouts()
        configure(p, args.policy)
        # These cold, long shapes never use the short-prompt graphs.
        p.prompt_graphs = None
        p.match_rows = False  # Grouped attention uses consecutive pairs.
        grouped = Grouped(args.work, p.target_blocks[0].out.lib)
        for block in p.target_blocks:
            block.out.lib = grouped
        p.spine = copy.copy(p.spine)
        p.spine.attention = Scratch().draft
        attention = prompt_int8.attend if args.int8_qk else None
        if args.fp16_qk:
            attention = partial(prompt_int8.attend, quantize=False)
        packed = configure_prompt(args, base, peaks, attention)
        p.prefill = partial(prefill, p, packed=packed, attention=attention)
        capture_spine(p, args.policy)
        config = dict(
            POLICIES[args.policy],
            decode_layout="grouped_both",
            prefill_projections=args.projections,
            prefill_int8_qk=args.int8_qk,
            prefill_fp16_qk=args.fp16_qk,
            prefill_last_only=args.last_only,
            prompt_peaks=peaks,
        )
        trial = span.measure(data, p.generate, args.policy, config, capacity)
        probe = linear_replay(p, base, packed, attention)
        tok = tokenizer(args.model)
        trial["summary"] = {}
        for name, rows in data.items():
            group = trial["groups"][name]
            stats = span.stats(tok, name, group, rows, capacity)
            total = 0
            for case, result in zip(rows, group["runs"]["128"], strict=True):
                ids = sequence(result)
                if predictions(probe, case["prompt"], ids) != ids:
                    raise ValueError(f"Changed decision at {name} {case['index']}")
                total += len(ids)
            trial["summary"][name] = dict(stats, causal_matches=total)
        with args.out.open("x") as f:
            json.dump(trial, f, allow_nan=False)
            f.write("\n")
    finally:
        base.close()


def paired_effect(control, other):
    """Resample entire 12-key prompts so lookups from one request stay together."""
    a = np.asarray(control, dtype=np.float64)
    b = np.asarray(other, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 5 or not len(a):
        raise ValueError("Expected one timing and grade row per prompt and engine")
    draws = paired.resample([np.column_stack((a, b))]).reshape(-1, 2, 5)
    result = {}
    for i, key in enumerate(("cap1", "cap128", "ttft")):
        result[key + "_ratio"] = a[:, i].sum() / b[:, i].sum()
        result[key + "_ratio_95"] = paired.interval(draws[:, 0, i] / draws[:, 1, i])
    for i, key, size in ((3, "all", 1), (4, "codes", 12)):
        scale = 100 / (len(a) * size)
        result[key + "_change_pp"] = scale * (b[:, i] - a[:, i]).sum()
        result[key + "_change_pp_95"] = paired.interval(scale * (draws[:, 1, i] - draws[:, 0, i]))
    return result


def compare(args):
    if args.out.exists() or len(args.compare) < 2 or args.local:
        raise ValueError("Expected two or more trials and a new output path")
    tok = tokenizer(args.model)
    capacity = max(CONTEXT, args.longest + max(span.LIMITS))
    group = f"{args.longest}-12"
    rows = span.dataset(args)[group]
    modes = {}
    peaks = None
    result = {
        "policy": args.policy,
        "scope": "Synthetic 12-key lookups. The first file sets the control. "
        "Latency ratios divide its time by the listed time. Grade changes are "
        "percentage points. Resample paired queries 10,000 times with seed 5090.",
        "inputs": digest(rows),
        "requests": len(rows),
        "prompt_tokens": len(rows[0]["prompt"]),
        "columns": ["cap1_ms", "cap128_ms", "cap128_first_ms", "all_in_order", "correct_codes"],
        "modes": modes,
    }
    for path in args.compare:
        raw = path.read_bytes()
        trial = json.loads(raw)
        config = trial["configuration"].copy()
        weights = config.pop("prefill_projections")
        int8 = config.pop("prefill_int8_qk")
        observed = config.pop("prompt_peaks")
        fp16 = config.pop("prefill_fp16_qk", False)
        last = config.pop("prefill_last_only", False)
        kind = "int8" if int8 else "fp16" if fp16 else "sdpa"
        key = f"{weights}_{kind}" + ("_last" if last else "")
        if (
            trial["policy"] != args.policy
            or trial["capacity"] != capacity
            or config != dict(POLICIES[args.policy], decode_layout="grouped_both")
            or set(trial["groups"]) != {group}
            or key in modes
            or not all(isinstance(x, bool) for x in (last, fp16, int8))
            or (fp16 and int8)
            or (last and weights not in ("fp8", "fp8_half"))
            or weights not in ("fp8", "fp8_half", "mlp", "nvfp4")
            or bool(observed) != (weights in ("nvfp4", "mlp"))
        ):
            raise ValueError(f"Duplicate or incompatible prefill configuration in {path.name}")
        if observed:
            if peaks is not None and peaks != observed:
                raise ValueError("Changed prefill calibration ranges")
            peaks = observed
        batch = trial["groups"][group]
        stats = span.stats(tok, group, batch, rows, capacity)
        first, full = (batch["runs"][str(n)] for n in span.LIMITS)
        outputs = [sequence(r) for r in full]
        stats["causal_matches"] = sum(map(len, outputs))
        if stats != trial["summary"][group]:
            raise ValueError("Raw measurements disagree with replay summary")
        samples = [
            [a["total_ms"], b["total_ms"], b["ttft_ms"], *span.code_hits(tok, case, b)]
            for case, a, b in zip(rows, first, full, strict=True)
        ]
        if not modes:
            result["control"] = key
            original, control = outputs, samples
        modes[key] = {
            **stats,
            **paired_effect(control, samples),
            "same_replies": sum(a == b for a, b in zip(outputs, original, strict=True)),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "samples": samples,
        }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.set_defaults(policy="mask4")
    cli.add_argument("--projections", choices=("fp8", "fp8_half", "mlp", "nvfp4"), default="fp8")
    cli.add_argument(
        "--last-only", action="store_true", help="Update only the final query in layer 36"
    )
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--int8-qk", action="store_true")
    modes.add_argument(
        "--fp16-qk", action="store_true", help="Keep the INT8 tile layout with unquantized Q and K"
    )
    cli.add_argument(
        "--longest", type=int, choices=tuple(n for n in span.BUDGETS if n <= 8192), default=8192
    )
    cli.add_argument("--extra-queries", type=int, default=64)
    cli.add_argument(
        "--compare", nargs="+", type=Path, help="Compare launches offline, control first"
    )
    options = cli.parse_args()
    if options.compare:
        compare(options)
        raise SystemExit(0)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(options)

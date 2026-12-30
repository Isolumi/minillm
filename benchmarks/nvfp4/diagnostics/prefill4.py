"""Compare FP8 prefill with reusing the calibrated four-bit target for the prompt."""

import copy
import ctypes as C
import json
import math
from functools import partial

import torch

from benchmarks.forktree import kernels as K
from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.native import check, pointers
from minillm.attention import sdpa
from minillm.tokenizer import tokenizer

from ..benchmark import POLICIES, Engine, configure, parser, prepare_engine, variant
from ..calibration import NAMES, SPLIT, calibrate
from ..comparison import span
from ..comparison.protocol import sequence
from ..matrix import FP, _require
from ..prefill import prefill
from .products import native, repack
from .split import Projection as SplitProjection
from .split import Scratch

# Layer indices are zero based. Keep the choice fixed for the entire run.
FP8_LAYERS = {"raw": (), "adjusted": (), "seventh": (6,), "mixed": tuple(range(7))}


def ranges(args, inputs):
    seq = [v["prompt"] for g, count in SPLIT.items() for v in inputs[g][:count]]
    result = {}

    def observe(i, name, x, pos, _weight):
        row = x.abs().amax(dim=1)
        result[f"{i}.{name}"] = [float(row[pos == 0].max()), float(row[pos > 0].max())]

    # Reuse the FP16 calibration pass, with no weight fitting or file writes.
    calibrate(args.model, args.work, seq, head_only=True, projection=None, observe=observe)
    return result


def packer(work):
    lib = C.CDLL(str((work / "rows.so").resolve()))
    lib.scaled_pack.argtypes = [C.c_void_p] * 5 + [C.c_int] * 3 + [C.c_float, C.c_int]
    return lib.scaled_pack


class Product:
    def __init__(self, encode, matrix, peak):
        self.encode = encode
        self.k = matrix.k
        self.refine = matrix.adaptive
        self.weight = repack(matrix.w, matrix.weight_scale)
        # E4M3 and E2M1 saturate at 448 and 6. Keep the decode ceiling as
        # a floor, then allow headroom above the FP16 development maximum.
        self.scale = max(matrix.activation_scale, 1.5 * peak / (448 * 6))
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid activation scale")
        self.tensor = torch.tensor(self.scale, dtype=torch.float32, device="cuda")

    def pack(self, x, weight=None, *, gate=False):
        n = x.size(1)
        _require(x, (1, n, self.k * (2 if gate else 1)), (FP,))
        if not 1 <= n <= 32768 or self.k != (12288 if gate else 4096):
            raise ValueError("Unexpected prompt dimensions")
        if weight is not None:
            _require(weight, (4096,), (FP,))
        padded = (n + 15) // 16 * 16
        bits = torch.empty((padded, self.k // 2), dtype=torch.uint8, device="cuda")
        if padded != n:
            bits[n:].zero_()
        scales = torch.zeros(
            ((n + 127) // 128 * 128 * self.k // 16,), dtype=torch.uint8, device="cuda"
        )
        check(
            self.encode(
                *pointers(x, weight, bits, scales),
                n,
                self.k,
                gate,
                1 / self.scale,
                self.refine,
            )
        )
        return bits.view(torch.float4_e2m1fn_x2), [
            scales.view(torch.float8_e4m3fn),
            self.tensor,
        ]

    def __call__(self, x, weight=None, *, gate=False):
        return native(self.pack(x, weight, gate=gate), self.weight)[None, : x.size(1)]


class PackedLayer:
    def __init__(self, encode, block, peaks, i, *, attention=None):
        self.attention = attention
        for name in NAMES:
            peak = max(peaks[f"{i}.{name}"]) if peaks else 0
            setattr(self, name, Product(encode, getattr(block, name), peak))

    def __call__(self, layer, x, pos, rot):
        z = self.qkv(x, layer.before)
        q = K.qkv(z, layer.norms, rot, pos, layer.cache)
        n = len(pos)
        attend = sdpa if self.attention is None else self.attention
        y = attend(q, layer.cache.keys[None, :n], layer.cache.values[None, :n], causal=n > 1)
        x = x + self.out(y.flatten(2).contiguous())
        return x + self.down(self.gate_up(x, layer.after), gate=True)


def long_trial(args, engine, control, packed, config, capacity):
    from benchmarks.forktree.diagnostics.causal import predictions

    if args.split:
        shared = Scratch()
        for block in engine.target_blocks:
            block.out = SplitProjection(block.out, shared)
    if config["split_draft"]:
        # The two graphs run serially. All 41 layers can share one set of buffers.
        if not args.split:
            shared = Scratch()
        engine.depth.spine.attention = shared.draft
    p = variant(engine, control, "spine4", args.pctree)
    p.prefill = partial(prefill, p, packed=packed)
    data = span.dataset(args)
    trial = span.measure(data, p.generate, "spine4", config, capacity)
    probe = copy.copy(engine)
    configure(probe, "spine4", draft=False)
    probe.prefill = partial(prefill, probe, packed=packed)
    probe.capture(ordered=False, fast_context=True)
    tok = tokenizer(args.model)
    summary = {}
    for group, rows in data.items():
        batch = trial["groups"][group]
        stats = span.stats(tok, group, batch, rows, capacity)
        total = 0
        for case, row in zip(rows, batch["runs"]["128"], strict=True):
            ids = sequence(row)
            if predictions(probe, case["prompt"], ids) != ids:
                raise ValueError(f"Changed causal prediction at {group} {case['index']}")
            total += len(ids)
        summary[group] = dict(stats, causal_matches=total)
    trial["summary"] = summary
    with args.out.open("x") as f:
        json.dump(trial, f, allow_nan=False)
        f.write("\n")


@torch.inference_mode()
def run(args):
    if args.local or args.out.exists() or args.out.with_suffix(".partial").exists():
        raise ValueError("Use calibrated weights and a new output path")
    if getattr(args, "extra_queries", 0) and not args.longest:
        raise ValueError("Specify a prompt budget with --longest")
    split_draft = getattr(args, "split_draft", False)
    if (args.split or split_draft) and not args.longest:
        raise ValueError("Split attention is a separate long-prompt diagnostic")
    inputs = cases(args.fork, args.model)
    peaks = {} if args.mode == "raw" else ranges(args, inputs)
    capacity = args.longest + max(span.LIMITS) if args.longest else 1152
    args.policies = ["spine4"]
    base, w = prepare_engine(args, engine=partial(Engine, capacity=capacity))
    try:
        encode = packer(args.work)
        packed = {
            i: PackedLayer(encode, b, peaks, i)
            for i, b in enumerate(base.target_blocks)
            if i not in FP8_LAYERS[args.mode]
        }
        cfg = dict(
            POLICIES["spine4"],
            prompt_mode=args.mode,
            fp8_layers=list(FP8_LAYERS[args.mode]),
            prompt_peaks=peaks,
            split=args.split,
            split_draft=split_draft,
        )
        if args.longest:
            long_trial(args, base, w, packed, cfg, capacity)
            return
        p = variant(base, w, "spine4", args.pctree)
        alt = copy.copy(p)
        alt.prefill = partial(prefill, alt, packed=packed)
        evaluate(
            {"spine4": p.generate, args.mode: alt.generate},
            args.suite,
            inputs,
            0,
            args.out,
            policies={"spine4": POLICIES["spine4"], args.mode: cfg},
        )
    finally:
        base.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--mode", choices=tuple(FP8_LAYERS), default="adjusted")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--suite", choices=("dev", "mix"), default="mix")
    group.add_argument("--longest", type=int, choices=span.BUDGETS)
    cli.add_argument("--split", action="store_true")
    cli.add_argument("--split-draft", action="store_true")
    cli.add_argument("--extra-queries", type=int, default=0)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

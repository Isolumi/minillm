"""Refit selected Qwen MLP weights to eight levels and read three bits per value.

This changes the target distribution. Preserve the FP8 prompt, NVFP4
activations, attention, head, proposal weights and tree. Check the compressed
implementation separately against *the same* refit in four-bit containers.
"""

import copy
import ctypes as C
import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.diagnostics.causal import predictions
from benchmarks.forktree.engine import FP, REQUEST
from benchmarks.forktree.prepare import verify_target

from .. import benchmark as bm
from .. import calibration
from ..comparison.protocol import sequence, validate

CONTROL = "prompt_tiles4"
MLP = ("gate_up", "down")
LAYERS = frozenset(range(36))
# Gate/up and down, respectively. Zero-based layers chosen by a development
# sensitivity sweep. Each gate/up matrix contains twice as many weights as down.
PLANS = {
    CONTROL: (set(), set()),
    "kl12": ({16, 27, 32, 33}, {29, 32, 33, 34}),
    "kl36": ({0, 1, 6, 12, 15, 16, 17, 26, 27, 29, 30, 31, 32, 33, 34}, {0, 28, 29, 32, 33, 34}),
    "loss90": (LAYERS - {5, 11, 18, 24}, LAYERS - {1, 3, 4, 5, 8, 12, 13, 14, 19, 20}),
    "all": (LAYERS, LAYERS),
}


def pair_tiles(bits, name, striped):
    """Match the gate/up or down column pair read by one thread block."""
    if bits.dtype != torch.uint8 or not bits.is_contiguous():
        raise ValueError("Expected contiguous E2M1 bytes")
    if name == "gate_up" and bits.shape == (1536, 64, 512) and not striped:
        return bits.view(2, -1, 512).transpose(0, 1)
    if name == "down" and bits.shape == (256, 192, 512):
        if striped:
            return bits.view(-1, 2, 512)
        return bits.view(128, 2, 192, 512).transpose(1, 2).reshape(-1, 2, 512)
    raise ValueError("Expected a Qwen MLP projection")


def unpack(packed):
    """Invert the two load planes, including the negative-zero remapping."""
    lo = packed[:, :128].reshape(-1, 32, 2, 2, 4).transpose(1, 2)
    a, b = lo.unbind(3)
    c = packed[:, 128:].reshape(-1, 32, 2, 4).transpose(1, 2)
    d = ((a & 0x44) >> 2) | ((b & 0x44) >> 1) | ((c & 0x44) << 1)
    u = torch.stack((a, b, c, d), 3) & 0xBB
    minus_two = (u >> 1) & ~(u << 1) & ~(u << 2) & 0x44
    return (u | minus_two).view(-1, 2, 512)


def pack(tiles):
    """Keep three words of every four by using bit 2 of each E2M1 nibble."""
    if tiles.dtype != torch.uint8 or tiles.ndim != 3 or tiles.shape[1:] != (2, 512):
        raise ValueError("Expected pairs of 16 by 64 tiles")
    a, b, c, d = tiles.reshape(-1, 2, 32, 4, 4).unbind(3)
    a = (a & 0xBB) | ((d & 0x11) << 2)
    b = (b & 0xBB) | ((d & 0x22) << 1)
    c = (c & 0xBB) | ((d & 0x88) >> 1)
    lo = torch.stack((a, b), 3).transpose(1, 2).reshape(-1, 128, 4)
    hi = c.transpose(1, 2).reshape(-1, 64, 4)
    packed = torch.cat((lo, hi), 1).contiguous()
    if not torch.equal(unpack(packed), tiles):
        raise ValueError("Weight lies outside the eight calibrated E2M1 codes")
    return packed


def native(work):
    lib = C.CDLL(str((work / "three.so").resolve()))
    p, i, f = C.c_void_p, C.c_int, C.c_float
    lib.three_fit.argtypes = [p] * 6 + [i] * 5 + [f]
    lib.three_norm.argtypes = [i] + [p] * 7 + [f, p]
    lib.three_gate.argtypes = [i] + [p] * 7 + [f, f]
    lib.three_down.argtypes = [i] + [p] * 6 + [i, i, i, f]
    return lib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refit(args, inputs):
    seq = calibration.samples(inputs, json.loads(args.dev.read_bytes()))
    dest = args.work / "three"
    dest.mkdir(exist_ok=False)
    solver = SimpleNamespace(feedback=native(args.work).three_fit)
    files = {}

    def observe(index, name, x, _positions, weight):
        if name not in MLP:
            return
        bits, scales, scale = calibration.fit(solver, x, weight, max_code=1.5)
        path = dest / f"{index}.{name}.safetensors"
        save_file({"bits": bits.cpu(), "scales": scales.cpu(), "global": scale}, path)
        files[path.name] = sha(path)
        if name == "down":
            print("Fitted layer", index + 1, flush=True)

    calibration.calibrate(
        args.model, args.work, seq, head_only=True, projection=None, observe=observe
    )
    manifest = {
        "samples": calibration.OUTPUT_SHA,
        "revision": REQUEST["revision"],
        "tokens": sum(map(len, seq)),
        "files": files,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_matrix(source, path, name):
    data = load_file(path, device="cuda")
    pair = data["bits"], data["scales"]
    scale = data["global"].item()
    if (
        not source.adaptive
        or source.rows != 32
        or scale != source.weight_scale * 4
        or any(
            a.shape != b.shape or a.dtype != b.dtype for a, b in zip(pair, source.w, strict=True)
        )
    ):
        raise ValueError(f"Unexpected projection or range at {path.name}")
    m = source.streamed(parallel=name == "down")
    m.w = pair
    m.weight_scale = scale
    m.compact_scales()
    if name == "down" and m.scale_bits == 6:
        m.stripe_down()
    m.prefetch_gate = name == "gate_up"
    m.stage_verifier()
    return m


def compress(source, name, lib):
    m = copy.copy(source)
    m.w = pack(pair_tiles(m.w[0], name, m.striped)), m.w[1]
    if name == "gate_up":
        m.lib = SimpleNamespace(
            gate_rms=m.lib.gate_rms, staged_norm=lib.three_norm, staged_gate=lib.three_gate
        )
    else:
        m._multiply = partial(lib.three_down, int(m.scale_bits == 6))
    return m


def check_layer(full, small, i):
    x, residual = torch.randn((2, 1, 32, 4096), dtype=FP, device="cuda")
    weight = torch.randn(4096, dtype=FP, device="cuda")

    def outputs(block, fill):
        gate, down = block
        for tensor in (*gate.x, *down.x):
            tensor.fill_(fill)
        y, h = gate.mlp(x, weight, residual, down)
        return [t.clone() for t in (*gate.x, *down.x, y, h)]

    expect, got = outputs(full, 0xA5), outputs(small, 0x5A)
    if not all(torch.equal(a, b) for a, b in zip(expect, got, strict=True)):
        raise ValueError(f"Repacked MLP differs from its four-bit representation in layer {i}")


def load_blocks(base, work):
    lib = native(work)
    path = work / "three"
    manifest = json.loads((path / "manifest.json").read_bytes())
    if manifest["samples"] != calibration.OUTPUT_SHA or manifest["revision"] != REQUEST["revision"]:
        raise ValueError("Incompatible three-bit calibration")
    blocks = []
    for i, block in enumerate(base.target_blocks):
        full, small = [], []
        for name in MLP:
            file = path / f"{i}.{name}.safetensors"
            if sha(file) != manifest["files"][file.name]:
                raise ValueError(f"Checksum mismatch for {file.name}")
            matrix = load_matrix(getattr(block, name), file, name)
            full.append(matrix)
            small.append(compress(matrix, name, lib))
        check_layer(full, small, i)
        blocks.append(small)
    return blocks


def select(control, blocks, plan):
    q = copy.copy(control)
    q.target_blocks = []
    for i, (source, small) in enumerate(zip(control.target_blocks, blocks, strict=True)):
        block = copy.copy(source)
        for name, layers, matrix in zip(MLP, PLANS[plan], small, strict=True):
            if i in layers:
                setattr(block, name, matrix)
        q.target_blocks.append(block)
    return q


def settings(plan, q):
    return {
        "base": CONTROL,
        "three_bit_layers": dict(zip(MLP, map(sorted, PLANS[plan]), strict=True)),
        "mlp_bytes": sum(
            t.nbytes for b in q.target_blocks for name in MLP for t in getattr(b, name).w
        ),
    }


def replay(args, inputs, base, blocks):
    raw = json.loads(args.replay.read_bytes())
    if raw["environment"]["three_fit_sha"] != sha(args.work / "three/manifest.json"):
        raise ValueError("Expected the same fitted weights")
    control = copy.copy(base)
    bm.configure(control, CONTROL, draft=False)
    report = {}
    for name, config in raw["policies"].items():
        q = select(control, blocks, name)
        if config != settings(name, q):
            raise ValueError("The MLP selection changed")
        q.capture(ordered=False, fast_context=True)
        report[name] = {}
        for label, group in raw["groups"].items():
            rows = group["rows"][name]
            validate(group, label, inputs[label], rows)
            n = 0
            for case, row in zip(inputs[label], rows, strict=True):
                ids = sequence(row)
                if predictions(q, case["prompt"], ids) != ids:
                    raise ValueError(f"Noncausal decision at {label}/{name}/{row['index']}")
                n += len(ids)
            report[name][label] = {"decisions": n, "requests": len(rows)}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


@torch.inference_mode()
def run(args):
    torch.manual_seed(5090)
    inputs = cases(args.fork, args.model)
    if args.dev:
        verify_target(args.model)
        return refit(args, inputs)
    if not args.out:
        raise ValueError("Supply --out for generation and replay")
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.policies = [CONTROL]
    args.local = False
    base, weights = bm.prepare_engine(args, draft=not args.replay)
    try:
        blocks = load_blocks(base, args.work)
        if args.replay:
            return replay(args, inputs, base, blocks)
        control = bm.variant(base, weights, CONTROL, args.pctree)
        runs = {CONTROL: control}
        for name in args.plans:
            q = select(control, blocks, name)
            bm.capture_spine(q, CONTROL)
            runs[name] = q
        evaluate(
            {k: q.generate for k, q in runs.items()},
            args.suite,
            inputs,
            args.offset,
            args.out,
            policies={name: settings(name, q) for name, q in runs.items()},
            extra_metadata={
                "nvfp4_sha": bm.source_sha(),
                "three_sha": sha(args.work / "three.so"),
                "three_fit_sha": sha(args.work / "three/manifest.json"),
            },
        )
    finally:
        base.close()


if __name__ == "__main__":
    cli = bm.parser(__doc__, output=False)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--dev", type=Path, help="Refit using the original compact calibration trial"
    )
    modes.add_argument("--replay", type=Path, help="Check every committed decision causally")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--suite", choices=("dev", "mix", "reserve"), default="mix")
    cli.add_argument("--offset", type=int, default=0)
    choices = list(PLANS)[1:]
    cli.add_argument("--plans", nargs="+", choices=choices, default=choices)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

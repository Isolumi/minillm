"""Separate changing the MLP's block scales from compressing the same scale values."""

import copy
import ctypes as C
import hashlib
import json
import struct
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.prepare import verify_target

from ..benchmark import POLICIES, configure, parser, prepare_engine, source_sha
from ..calibration import OUTPUT_SHA, calibrate, fit, samples
from ..spine import Tree

MLP = ("gate_up", "down")
MAX_MSE = 0.8


def codebook(scales):
    """Minimize squared distance in the ordered positive E4M3 codes, a proxy for log error."""
    data = np.asarray(scales)
    if data.dtype != np.uint8 or not data.size or data.min() < 1 or data.max() > 126:
        raise ValueError("Expected positive finite E4M3 scales")
    counts = np.bincount(data.ravel(), minlength=127)
    x = np.arange(127)
    # The small prior keeps empty intervals well-defined. Preserve range for
    # the few unusually large blocks, which are expensive to clip.
    weight = counts + 1e-10 * data.size
    weight[-1] += 0.01 * data.size

    def totals(values):
        p = np.cumsum(values)
        return p[None, :] - np.pad(p, (1, 0))[:-1, None]

    mass, moment = totals(weight), totals(weight * x)
    centers = np.rint(moment / np.maximum(mass, 1e-12)).clip(1, 126).astype(np.int32)
    cost = totals(weight * (x * x)) - 2 * centers * moment + centers**2 * mass
    cost[np.tril_indices(len(x), -1)] = np.inf
    # opt[j] is the cost of encoding the prefix ending at j. Try every
    # start of the final interval, then backtrack the 16 winning centers.
    opt = cost[0]
    links = []
    for _ in range(15):
        choices = np.r_[np.inf, opt[:-1]][:, None] + cost
        links.append(choices.argmin(0))
        opt = choices.min(0)
    last = len(x) - 1
    selected = []
    for link in reversed(links):
        start = link[last]
        selected.append(centers[start, last])
        last = start - 1
    values = np.array([centers[0, last], *reversed(selected)])
    validate(values.tolist())
    error = np.abs(values[:, None] - x).min(0)
    return values.tolist(), float((error**2 * counts).sum() / data.size)


def validate(values):
    if (
        len(values) != 16
        or not all(isinstance(v, int) for v in values)
        or not all(a < b for a, b in zip([0, *values], [*values, 127], strict=True))
    ):
        raise ValueError("Expected 16 increasing E4M3 scale codes in 1..126")
    return struct.unpack("<4I", bytes(values))


def pack(scales, values):
    """Keep both 8-column MMA fragments of a lane in one 32-bit read."""
    validate(values)
    if scales.dtype != torch.uint8 or scales.ndim != 3 or scales.shape[-1] != 64:
        raise ValueError("Expected 64 scale bytes per tile")
    lut = torch.full((256,), 255, device=scales.device, dtype=torch.uint8)
    lut[torch.tensor(values, device=scales.device)] = torch.arange(
        16, dtype=torch.uint8, device=scales.device
    )
    v = lut[scales.long()].view(*scales.shape[:2], 8, 2, 4)
    if v.max().item() > 15:
        raise ValueError("Unrepresentable scale after fitting")
    return (v[..., 0, :] | (v[..., 1, :] << 4)).flatten(2)


def native(work):
    lib = C.CDLL(str((work / "levels.so").resolve()))
    u, p, i, f = C.c_uint, C.c_void_p, C.c_int, C.c_float
    lib.levels_gate.argtypes = [u] * 4 + [p] * 7 + [f, f]
    lib.levels_down.argtypes = [u] * 4 + [p] * 6 + [i, i, i, f]
    lib.levels_fit.argtypes = [u] * 4 + [p] * 6 + [i] * 5 + [f]
    return lib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def refit(args, inputs):
    """Refit only eligible matrices using the original, pinned calibration activations."""
    seq = samples(inputs, json.loads(args.dev.read_bytes()))
    base = args.work / "calibration"
    original = json.loads((base / "manifest.json").read_bytes())
    if original["samples"] != OUTPUT_SHA:
        raise ValueError("Unrecognized calibration set")
    path = args.work / "levels"
    path.mkdir(exist_ok=False)
    lib = native(args.work)
    tables = {}

    def observe(index, name, x, _pos, weight):
        if name not in MLP:
            return
        src = base / f"{index}.safetensors"
        if sha(src) != original["layers"][index]:
            raise ValueError(f"Calibration checksum failed at layer {index}")
        with safe_open(src, framework="np") as f:
            values, error = codebook(f.get_tensor(name + ".scales"))
        key = f"{index}.{name}"
        tables[key] = {"values": values, "mse": error}
        if error > MAX_MSE:
            return
        solver = SimpleNamespace(feedback=partial(lib.levels_fit, *validate(values)))
        bits, scales, scale = fit(solver, x, weight)
        dest = path / (key + ".safetensors")
        save_file({"bits": bits.cpu(), "scales": scales.cpu(), "global": scale}, dest)
        tables[key]["sha256"] = sha(dest)

    calibrate(
        args.model, args.work, seq, head_only=True, projection=None, observe=observe
    )
    manifest = {"base": sha(base / "manifest.json"), "tables": tables}
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def use_table(m, name, lib, values):
    if m.rows != 32 or not m.adaptive:
        raise ValueError("Requires a calibrated, 32-row MLP")
    code = validate(values)
    if name == "gate_up" and (m.n, m.k) == (24576, 4096):
        m.lib = SimpleNamespace(gate_up=partial(lib.levels_gate, *code), rms=m.lib.rms)
    elif name == "down" and (m.n, m.k) == (4096, 12288):
        m._multiply = partial(lib.levels_down, *code)
    else:
        raise ValueError("Expected an MLP projection")
    m.w = m.w[0], pack(m.w[1], values)


def variants(p, work, projections):
    def clone():
        q = copy.copy(p.depth)
        q.spine = copy.copy(q.spine)
        configure(q, "spine4")
        return q

    regular, refitted, compressed = clone(), clone(), clone()
    lib = native(work)
    path = work / "levels"
    source = json.loads((path / "manifest.json").read_bytes())
    if source["base"] != sha(work / "calibration/manifest.json"):
        raise ValueError("Scale tables were fit to a different calibration")
    for i, block in enumerate(refitted.target_blocks):
        for name in projections:
            current = getattr(block, name)
            packed = getattr(compressed.target_blocks[i], name)
            key = f"{i}.{name}"
            record = source["tables"][key]
            if record["mse"] > MAX_MSE:
                continue
            src = path / (key + ".safetensors")
            if sha(src) != record["sha256"]:
                raise ValueError(f"Scale calibration checksum failed at {key}")
            data = load_file(src, device="cuda")
            pair = (data["bits"], data["scales"])
            if data["global"].item() != current.weight_scale or any(
                a.shape != b.shape or a.dtype != b.dtype
                for a, b in zip(pair, current.w, strict=True)
            ):
                raise ValueError(f"Scale calibration shape or range mismatch at {key}")
            current.w = packed.w = pair
            use_table(packed, name, lib, record["values"])
    return {"spine4": regular, "refit": refitted, "compressed": compressed}


@torch.inference_mode()
def run(args):
    verify_target(args.model)
    inputs = cases(args.fork, args.model)
    if args.dev:
        refit(args, inputs)
        return
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    args.policies = ["spine4"]
    args.local = False
    p, _ = prepare_engine(args)
    try:
        models = variants(p, args.work, args.projections)
        policies = {}
        for mode, q in models.items():
            q.capture(search=Tree(q, args.work), ordered=True, fast_context=True)
            size = sum(
                v.nbytes
                for b in q.target_blocks
                for name in MLP
                for v in getattr(b, name).w
            )
            policies[mode] = dict(
                POLICIES["spine4"],
                scale_storage=mode,
                mlp_bytes=size,
                refitted=args.projections if mode != "spine4" else [],
            )
        result = {mode: q.generate for mode, q in models.items()}
        evaluate(
            result,
            args.suite,
            inputs,
            args.offset,
            args.out,
            policies=policies,
            extra_metadata={
                "nvfp4_sha": source_sha(),
                "levels_sha": sha(args.work / "levels.so"),
                "tables_sha": sha(args.work / "levels/manifest.json"),
                "spine_basis_sha": p.depth.spine.signature,
            },
        )
        groups = json.loads(args.out.read_bytes())["groups"]
        for group in groups.values():
            rows = group["rows"]
            for a, b in zip(rows["refit"], rows["compressed"], strict=True):
                for key in (
                    "index",
                    "output_ids",
                    "terminal_id",
                    "block_lengths",
                    "lookup_rounds",
                ):
                    if a[key] != b[key]:
                        raise ValueError(
                            f"Refit differs from packed execution at {a['index']}.{key}"
                        )
    finally:
        p.close()


if __name__ == "__main__":
    cli = parser(__doc__, output=False)
    command = cli.add_mutually_exclusive_group(required=True)
    command.add_argument(
        "--dev", type=Path, help="Fit from the original development trial"
    )
    command.add_argument("--out", type=Path, help="Run all three controls interleaved")
    cli.add_argument(
        "--suite", choices=("dev", "mix", "reserve", "quality", "full"), default="mix"
    )
    cli.add_argument("--projections", choices=MLP, nargs="+", default=list(MLP))
    cli.add_argument("--offset", type=int, default=0)
    args = cli.parse_args()
    if len(set(args.projections)) != len(args.projections):
        cli.error("Duplicate projection")
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(5090)
        run(args)

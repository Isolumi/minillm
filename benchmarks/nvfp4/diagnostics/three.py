"""Refit selected Qwen MLP weights to eight levels and read three bits per value.

This changes the target distribution. Preserve the FP8 prompt, NVFP4
activations, attention, head, proposal weights and tree. Check the compressed
implementation separately against *the same* refit in four-bit containers.
"""

import copy
import ctypes as C
import hashlib
import json
from enum import Enum
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from benchmarks.forktree.benchmark import SUITES, evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.diagnostics.causal import predictions
from benchmarks.forktree.engine import FP, REQUEST
from benchmarks.forktree.prepare import verify_files, verify_target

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


class Table(Enum):
    """The fitted values, CUDA entry points and on-disk weights must agree."""

    NARROW = "three"
    DUAL = "dual"
    FIXED = "fixed"


def add_table_options(cli, *, default=None):
    tables = cli.add_mutually_exclusive_group()
    cli.set_defaults(table=default)
    tables.add_argument(
        "--dual",
        dest="table",
        action="store_const",
        const=Table.DUAL,
        help="Select one of two magnitude tables per group",
    )
    tables.add_argument(
        "--fixed",
        dest="table",
        action="store_const",
        const=Table.FIXED,
        help="Use the same four signed magnitudes in every group",
    )


def server_name(table):
    if table is None:
        return "nvfp4"
    if table not in (Table.DUAL, Table.FIXED):
        raise ValueError("Choose a supported three-bit table")
    return f"{table.value}3"


def pair_tiles(bits, name, striped, *, size=512):
    """Match the gate/up or down column pair read by one thread block."""
    if size not in (64, 512) or bits.dtype != torch.uint8 or not bits.is_contiguous():
        raise ValueError("Expected contiguous E2M1 or scale bytes")
    if name == "gate_up" and bits.shape == (1536, 64, size) and not striped:
        return bits.view(2, -1, size).transpose(0, 1)
    if name == "down" and bits.shape == (256, 192, size):
        if striped:
            return bits.view(-1, 2, size)
        return bits.view(128, 2, 192, size).transpose(1, 2).reshape(-1, 2, size)
    raise ValueError("Expected a Qwen MLP projection")


def unpack(packed, *, tables=None):
    """Invert the two load planes and reconstruct the calibrated E2M1 bytes."""
    lo = packed[:, :128].reshape(-1, 32, 2, 2, 4).transpose(1, 2)
    a, b = lo.unbind(3)
    c = packed[:, 128:].reshape(-1, 32, 2, 4).transpose(1, 2)
    d = ((a & 0x44) >> 2) | ((b & 0x44) >> 1) | ((c & 0x44) << 1)
    u = torch.stack((a, b, c, d), 3) & 0xBB
    if tables is not None:
        if tables.dtype != torch.uint8 or tables.shape != (packed.shape[0], 2, 64):
            raise ValueError("Expected one table selector per group of 16 weights")
        # Scale layout is row % 8, row // 8, group // 2, group % 2.
        # Operand bytes interleave halves of the row and column groups.
        alt = tables.reshape(-1, 8, 2, 2, 2).permute(0, 1, 4, 3, 2) >= 128
        u = u.view(-1, 8, 2, 2, 2, 2, 4)
        primary = u | (((u << 1) | ~(u << 2)) & 0x44)
        correction = (~u & 0x11) * alt[:, :, :, None, :, :, None]
        return (primary - correction).view(-1, 2, 512)
    minus_two = (u >> 1) & ~(u << 1) & ~(u << 2) & 0x44
    return (u | minus_two).view(-1, 2, 512)


def pack(tiles, *, tables=None):
    """Keep three words of every four by using bit 2 of each E2M1 nibble."""
    if tiles.dtype != torch.uint8 or tiles.ndim != 3 or tiles.shape[1:] != (2, 512):
        raise ValueError("Expected pairs of 16 by 64 tiles")
    values = tiles
    if tables is not None:
        # Primary magnitudes 4,1,6,7 and alternate 3,1,5,7 map to the
        # same two-bit indices. The round trip rejects all other codes.
        def encode(code):
            return (code & 8) | (0, 1, 2, 0, 0, 2, 2, 3)[code & 7]

        lut = torch.tensor(
            [encode(i) | (encode(i >> 4) << 4) for i in range(256)],
            device=tiles.device,
            dtype=torch.uint8,
        )
        values = lut[tiles.int()]
    a, b, c, d = values.reshape(-1, 2, 32, 4, 4).unbind(3)
    a = (a & 0xBB) | ((d & 0x11) << 2)
    b = (b & 0xBB) | ((d & 0x22) << 1)
    c = (c & 0xBB) | ((d & 0x88) >> 1)
    lo = torch.stack((a, b), 3).transpose(1, 2).reshape(-1, 128, 4)
    hi = c.transpose(1, 2).reshape(-1, 64, 4)
    packed = torch.cat((lo, hi), 1).contiguous()
    if not torch.equal(unpack(packed, tables=tables), tiles):
        raise ValueError("Weight lies outside the eight calibrated E2M1 codes")
    return packed


def native(work, *, table=Table.NARROW):
    lib = C.CDLL(str((work / "three.so").resolve()))
    p, i, f = C.c_void_p, C.c_int, C.c_float
    prefix = table.value
    fit = getattr(lib, f"{prefix}_fit")
    # The v2 kernels read striped weights. Fail before launching a stale build.
    suffix = "_v2" if table is Table.DUAL else ""
    gate = getattr(lib, f"{prefix}_gate{suffix}")
    down = getattr(lib, f"{prefix}_down{suffix}")
    fit.argtypes = [p] * 6 + [i] * 5 + [f]
    lib.three_norm.argtypes = [i] + [p] * 7 + [f, p]
    gate.argtypes = [i] + [p] * 7 + [f, f]
    down.argtypes = [i] + [p] * 6 + [i, i, i, f]
    return SimpleNamespace(
        three_fit=fit, three_norm=lib.three_norm, three_gate=gate, three_down=down
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def directory(work, table):
    return work / ("three" if table is Table.NARROW else f"three-{table.value}")


def refit(args, inputs):
    seq = calibration.samples(inputs, json.loads(args.dev.read_bytes()))
    dest = directory(args.work, args.table)
    solver = SimpleNamespace(feedback=native(args.work, table=args.table).three_fit)
    dest.mkdir(exist_ok=False)
    files = {}

    def observe(index, name, x, _positions, weight):
        if name not in MLP:
            return
        bits, scales, scale = calibration.fit(
            solver, x, weight, max_code=1.5 if args.table is Table.NARROW else 6
        )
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
    if args.table is not Table.NARROW:
        manifest[args.table.value] = True
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_matrix(source, path, name, *, table=Table.NARROW):
    data = load_file(path, device="cuda")
    pair = data["bits"], data["scales"]
    scale = data["global"].item()
    if (
        not source.adaptive
        or source.rows != 32
        or scale != source.weight_scale * (4 if table is Table.NARROW else 1)
        or any(
            a.shape != b.shape or a.dtype != b.dtype for a, b in zip(pair, source.w, strict=True)
        )
    ):
        raise ValueError(f"Unexpected projection or range at {path.name}")
    m = source.streamed(parallel=name == "down")
    flagged = None
    m.w = pair
    m.weight_scale = scale
    if table is not Table.NARROW:
        flagged = pair[1]
        positive = flagged & 127 if table is Table.DUAL else flagged
        if not bool(((positive > 0) & (positive < 127)).all()):
            raise ValueError("Expected finite positive block scales")
        m.w = pair[0], positive
    if table is Table.NARROW:
        m.compact_scales()
    if name == "down" and m.scale_bits == 6:
        m.stripe_down()
    m.prefetch_gate = name == "gate_up"
    m.stage_verifier()
    return m, flagged


def stripe_pairs(data, tiles):
    """Place eight consecutive K tiles per block next to the next block's eight."""
    return data.view(-1, tiles // 8, 8, *data.shape[1:]).transpose(0, 1).contiguous().view_as(data)


def striped_layout(packed, tables, name, table):
    """The dual gate keeps planar scales. The other kernels pair the scale reads."""
    if table is Table.DUAL and name == "gate_up":
        # Restore the two planar scale arrays from pair_tiles' transposed view.
        return stripe_pairs(packed, 64), tables.transpose(0, 1).view(1536, 64, 64)
    scales = tables.view(-1, 2, 8, 8).transpose(1, 2).reshape(-1, 128)
    tiles = 64 if name == "gate_up" else 192
    return stripe_pairs(packed, tiles), stripe_pairs(scales, tiles)


def compress(source, name, lib, flagged=None, *, table=Table.NARROW):
    m = copy.copy(source)
    tables = pair_tiles(flagged, name, False, size=64) if flagged is not None else None
    packed = pack(pair_tiles(m.w[0], name, m.striped), tables=tables)
    if table is not Table.NARROW:
        m.w = striped_layout(packed, tables, name, table)
    else:
        m.w = packed, m.w[1]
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


def checked_files(work, count, *, table=Table.NARROW):
    path = directory(work, table)
    manifest = json.loads((path / "manifest.json").read_bytes())
    if (
        manifest["samples"] != calibration.OUTPUT_SHA
        or manifest["revision"] != REQUEST["revision"]
        or manifest.get("dual", False) is not (table is Table.DUAL)
        or manifest.get("fixed", False) is not (table is Table.FIXED)
    ):
        raise ValueError("Incompatible three-bit calibration")
    files = [{name: path / f"{i}.{name}.safetensors" for name in MLP} for i in range(count)]
    verify_files((f, manifest["files"][f.name]) for layer in files for f in layer.values())
    return files


def load_blocks(base, work, *, table=Table.NARROW, files=None):
    lib = native(work, table=table)
    if files is None:
        files = checked_files(work, len(base.target_blocks), table=table)
    blocks = []
    for i, (block, paths) in enumerate(zip(base.target_blocks, files, strict=True)):
        full, small = [], []
        for name in MLP:
            matrix, flagged = load_matrix(getattr(block, name), paths[name], name, table=table)
            full.append(matrix)
            small.append(compress(matrix, name, lib, flagged, table=table))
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


def matches(meta, work, table):
    """Refuse a different kernel, calibration or signed value table."""
    return (
        meta.get("dual_tables", False) is (table is Table.DUAL)
        and meta.get("fixed_table", False) is (table is Table.FIXED)
        and meta.get("three_fit_sha") == sha(directory(work, table) / "manifest.json")
        and meta.get("three_sha") == sha(work / "three.so")
    )


def read_trial(path, work, table):
    raw = json.loads(path.read_bytes())
    if not matches(raw["environment"], work, table):
        raise ValueError("Expected the same three-bit implementation and fitted weights")
    if set(raw["groups"]) != set(SUITES[raw["suite"]]):
        raise ValueError("Incomplete three-bit trial")
    return raw


def replay(args, inputs, base, blocks, raw):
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
    raw = read_trial(args.replay, args.work, args.table) if args.replay else None
    suite = raw["suite"] if raw else args.suite
    inputs = cases(args.fork, args.model, remaining=suite == "fresh")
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
        blocks = load_blocks(base, args.work, table=args.table)
        if raw:
            return replay(args, inputs, base, blocks, raw)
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
                "three_fit_sha": sha(directory(args.work, args.table) / "manifest.json"),
                "dual_tables": args.table is Table.DUAL,
                "fixed_table": args.table is Table.FIXED,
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
    add_table_options(cli, default=Table.NARROW)
    cli.add_argument("--suite", choices=("dev", "mix", "reserve", "fresh"), default="mix")
    cli.add_argument("--offset", type=int, default=0)
    choices = list(PLANS)[1:]
    cli.add_argument("--plans", nargs="+", choices=choices, default=choices)
    args = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)

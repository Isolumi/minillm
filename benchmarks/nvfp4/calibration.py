"""Fit Qwen's four decode projections per layer to fixed development activations.

The teacher is the FP16 checkpoint. Only the input Gram matrices are used.
Every prompt has its own causal mask. Nothing is fit on measured prompts.
"""

import ctypes as C
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import all_ids
from benchmarks.forktree.engine import FP, REQUEST
from benchmarks.forktree.native import check, pointers
from benchmarks.forktree.prepare import verify_files, verify_target
from minillm.attention import angles, rotate, sdpa
from minillm.layers import get_norm

from .matrix import _storage
from .output import fit_output

SPLIT = {"dev_instructions": 24, "dev_math": 36}
# Pin both the input set (checked by digest) and compact's greedy continuations.
OUTPUT_SHA = "997ff7910d243ff8b782a986812e60bf79c91d7b0e156e91b133dc7120339248"
NAMES = ("qkv", "out", "gate_up", "down")


def samples(inputs, trial):
    outputs = []
    seq = []
    for group, limit in SPLIT.items():
        data = trial["groups"][group]
        if data["input_sha"] != digest(inputs[group]):
            raise ValueError("Unexpected development inputs")
        rows = data["rows"]["compact"]
        for case, row in zip(inputs[group][:limit], rows[:limit], strict=True):
            if case["index"] != row["index"]:
                raise ValueError("Unexpected calibration order")
            ids = all_ids(row)
            outputs.append((row["index"], ids))
            # Stop IDs and last visible tokens at the cap never go back into Qwen.
            seq.append(case["prompt"] + ids[:-1])
    sha = hashlib.sha256(json.dumps(outputs, separators=(",", ":")).encode()).hexdigest()
    if sha != OUTPUT_SHA:
        raise ValueError("Expected the pinned compact continuations")
    return seq


def factor(x):
    """R.T @ R = inverse(X.T @ X / n + damping * I), with R upper triangular."""
    for dtype in (torch.float32, torch.float64):
        y = x.to(dtype)
        h = (y.T @ y).div_(len(y))
        del y
        h.diagonal().add_(0.01 * h.diagonal().mean())
        # Reverse both axes to factor H = U @ U.T. Large outliers in the
        # down projection can exhaust FP32 precision, so retry in FP64.
        lower, info = torch.linalg.cholesky_ex(h.flip(0, 1))
        del h
        if info.item() == 0:
            upper = lower.float().flip(0, 1)
            return torch.linalg.solve_triangular(
                upper, torch.eye(upper.size(0), device=upper.device), upper=True
            ).contiguous()
        del lower
    raise ValueError("Failed to factor the damped activation Gram matrix")


def fit(lib, x, weight, *, max_code=6):
    """Search scales for groups of 16, delaying the trailing update by 256 columns."""
    n, k = weight.shape
    step = 256
    if n % 16 or k % step or x.shape[1] != k or weight.dtype != FP:
        raise ValueError("Unexpected weight or calibration shape")
    scale = weight.abs().amax().item() / (448 * max_code)
    r = factor(x)
    packed = _storage(n, k)
    a = weight.float().contiguous()
    err = torch.empty((n, step), device=a.device, dtype=torch.float32)
    for start in range(0, k, step):
        end = start + step
        for i in range(start, end, 16):
            offset = i - start
            check(lib.feedback(*pointers(a, r, err, *packed), n, k, i, step, offset, 1 / scale))
            if i + 16 < end:
                a[:, i + 16 : end].addmm_(
                    err[:, offset : offset + 16], r[i : i + 16, i + 16 : end], alpha=-1
                )
        if end < k:
            a[:, end:].addmm_(err, r[start:end, end:], alpha=-1)
    if not torch.isfinite(err).all():
        raise ValueError("Nonfinite quantization error")
    return (*packed, torch.tensor(scale, dtype=torch.double))


@torch.inference_mode()
def calibrate(model, work, seq, *, head_only=False, projection=fit_output, observe=None):
    lib = C.CDLL(str((work / "feedback.so").resolve()))
    lib.feedback.argtypes = [C.c_void_p] * 6 + [C.c_int] * 5 + [C.c_float]
    dest = work / "calibration"
    if not head_only:
        dest.mkdir(exist_ok=False)
    files = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]

    def read(name):
        with safe_open(model / files[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).to(device="cuda", dtype=FP)

    norm = get_norm("triton")
    lengths = list(map(len, seq))
    pos = torch.cat([torch.arange(m, device="cuda") for m in lengths])
    rot = angles(pos, FP)
    tokens = torch.tensor([s for row in seq for s in row], device="cuda", dtype=torch.long)
    h = F.embedding(tokens, read("model.embed_tokens.weight"))
    hashes = []
    for i in range(36):

        def get(name, i=i):
            return read(f"model.layers.{i}.{name}")

        result = {}

        def project(name, w, x, result=result, index=i):
            if observe is not None:
                observe(index, name, x, pos, w)
            if head_only:
                return F.linear(x, w)
            for suffix, tensor in zip(("bits", "scales", "global"), fit(lib, x, w), strict=True):
                result[name + "." + suffix] = tensor.cpu()
            return F.linear(x, w)

        a = norm(h, get("input_layernorm.weight"))
        raw = project("qkv", torch.cat([get(f"self_attn.{j}_proj.weight") for j in "qkv"]), a)
        q, k, v = [t.view(1, len(tokens), -1, 128) for t in raw.split((4096, 1024, 1024), -1)]
        q = rotate(norm(q.contiguous(), get("self_attn.q_norm.weight")), rot)
        k = rotate(norm(k.contiguous(), get("self_attn.k_norm.weight")), rot)
        chunks = zip(*(t.split(lengths, 1) for t in (q, k, v)), strict=True)
        y = torch.cat([sdpa(qr, kr, vr, causal=True) for qr, kr, vr in chunks], dim=1)
        h += project("out", get("self_attn.o_proj.weight"), y.reshape(-1, 4096))
        a = norm(h, get("post_attention_layernorm.weight"))
        raw = project(
            "gate_up", torch.cat([get("mlp.gate_proj.weight"), get("mlp.up_proj.weight")]), a
        )
        gate, up = raw.chunk(2, -1)
        h += project("down", get("mlp.down_proj.weight"), F.silu(gate) * up)
        if head_only:
            continue
        path = dest / f"{i}.safetensors"
        save_file(result, path)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        print(f"Fitted layer {i + 1}/36", flush=True)
    if projection is not None:
        projection(norm(h, read("model.norm.weight")), read("lm_head.weight"), work)
    if head_only:
        return
    manifest = {
        "revision": REQUEST["revision"],
        "tokens": len(tokens),
        "samples": OUTPUT_SHA,
        "layers": hashes,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def read_calibration(work, count):
    """Check all layer hashes before mapping the packed files on the CPU."""
    from safetensors.torch import load_file

    directory = work / "calibration"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["samples"] != OUTPUT_SHA or manifest["revision"] != REQUEST["revision"]:
        raise ValueError("Calibration uses different samples or a different checkpoint")
    files = [(directory / f"{i}.safetensors", sha) for i, sha in enumerate(manifest["layers"])]
    if len(files) != count:
        raise ValueError("Calibration layer count changed")
    verify_files(files)
    return [load_file(path) for path, _ in files]


def load_calibration(work, blocks):
    """Replace only the target's four packed projections, checking every layer."""
    apply_calibration(read_calibration(work, len(blocks)), blocks)


def apply_calibration(layers, blocks):
    for index, (block, tensors) in enumerate(zip(blocks, layers, strict=True)):
        for name in NAMES:
            matrix = getattr(block, name)
            if tensors[name + ".global"].item() != matrix.weight_scale:
                raise ValueError(f"Unexpected weight range for {index}.{name}")
            for suffix, buffer in zip(("bits", "scales"), matrix.w, strict=True):
                data = tensors[name + "." + suffix]
                if data.dtype != buffer.dtype or data.shape != buffer.shape:
                    raise ValueError(f"Invalid packed tensor for {index}.{name}")
                buffer.copy_(data)
            # Allow for outliers during decode. The E4M3 factors still adapt
            # locally, trying two candidate scales in each MLP block.
            matrix.activation_scale *= 4
            matrix.adaptive = name in ("gate_up", "down")


if __name__ == "__main__":
    from .benchmark import parser

    cli = parser(__doc__, output=False)
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument(
        "--head-only", action="store_true", help="Fit just the optional reduced output projection"
    )
    args = cli.parse_args()
    verify_target(args.model)
    inputs = cases(args.fork, args.model)
    calibrate(
        args.model,
        args.work,
        samples(inputs, json.loads(args.dev.read_bytes())),
        head_only=args.head_only,
    )

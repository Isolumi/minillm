"""Hold matrix kernels and inputs fixed as physical weight reuse changes.

The packed weights and scales repeat separate 2 MiB patterns. Full and small allocations have
identical virtual layouts. All compared outputs must be bit-equivalent.
Synthetic data never contributes to a generated reply.
"""

import copy
import json
import math
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch
from cuda.bindings import driver as d

from benchmarks.forktree.native import check
from benchmarks.nvfp4.bandwidth import times
from benchmarks.nvfp4.benchmark import parser
from benchmarks.nvfp4.matrix import Matrix, _storage, library

MIB = 1024**2
SHAPES = {"qkv": (6144, 4096), "out": (4096, 4096), "down": (4096, 12288), "gate_up": (24576, 4096)}
LAYERS = 36


def call(f, *args):
    status, *result = f(*args)
    if status != d.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{f.__name__} returned {status!r}")
    if result:
        return result[0]


@contextmanager
def region(pattern, length, single):
    device = torch.cuda.current_device()
    prop = d.CUmemAllocationProp()
    prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    loc = d.CUmemLocation()
    loc.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    loc.id = device
    prop.location = loc
    gran = call(
        d.cuMemGetAllocationGranularity,
        prop,
        d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    )
    step = pattern.nbytes
    if step % gran or length <= 0 or not pattern.is_contiguous() or not pattern.is_cuda:
        raise ValueError("Expected a CUDA pattern aligned to the device allocation granularity")
    size = math.ceil(length / step) * step
    access = d.CUmemAccessDesc()
    access.location = loc
    access.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    with ExitStack() as cleanup:
        base = call(d.cuMemAddressReserve, size, 0, 0, 0)
        cleanup.callback(call, d.cuMemAddressFree, base, size)
        handle = None
        for offset in range(0, size, step):
            if handle is None or not single:
                handle = call(d.cuMemCreate, step, prop, 0)
                cleanup.callback(call, d.cuMemRelease, handle)
            addr = int(base) + offset
            call(d.cuMemMap, addr, step, 0, handle, 0)
            cleanup.callback(call, d.cuMemUnmap, addr, step)
        call(d.cuMemSetAccess, base, size, [access], 1)
        stream = torch.cuda.current_stream().cuda_stream
        # Initialize a shared page via one alias only, and synchronize
        # before any read from another mapping of the same allocation.
        for off in range(0, step if single else size, step):
            call(d.cuMemcpyDtoDAsync, int(base) + off, pattern.data_ptr(), step, stream)
        torch.cuda.current_stream().synchronize()
        try:
            yield int(base)
        finally:
            torch.cuda.synchronize()


def sample(
    lib, name, precision, *, striped=False, striped_mlp=False, staged=False, tuned_qkv=False
):
    n, k = SHAPES[name]
    m = Matrix(lib, torch.randn(n, k, device="cuda", dtype=torch.half), 32, 6.0)
    m = m.streamed(parallel=name != "gate_up")
    m.project(torch.randn(32, k, device="cuda", dtype=torch.half))
    count = len(precision)
    valid_counts = {LAYERS - 1, LAYERS} if name == "qkv" else {LAYERS}
    if count not in valid_counts or set(precision) - {6, 8}:
        raise ValueError("Expected one six or eight bit scale layout per layer")
    if striped and (name != "down" or 6 not in precision):
        raise ValueError("Only a compact down projection can use stripes")
    if tuned_qkv and (not staged or name != "qkv" or 6 not in precision):
        raise ValueError("Expected a tuned compact QKV projection")
    if striped_mlp and (not staged or name not in ("gate_up", "down") or 6 not in precision):
        raise ValueError("Expected compact MLP measurements")
    bits, scales = m.w
    kernels = {8: m}
    if 6 in precision:
        six = copy.copy(m)
        six.w = bits, torch.randint_like(scales, 64, 127)
        six.compact_scales()
        if striped:
            six.stripe_down()
        kernels[6] = six
    # Match both schedules in a mixed run. A layer that kept eight-bit scales
    # still uses the staged kernel, even when it cannot use the new layout.
    if staged:
        for matrix in kernels.values():
            matrix.adaptive = name in ("gate_up", "down")
            matrix.stage_verifier()
            if tuned_qkv:
                matrix.retime_qkv()
            if striped_mlp:
                matrix.order_mlp()
    launches = []
    scale_bytes = 0
    for depth in precision:
        matrix = kernels[depth]
        op = matrix.gate_kernel() if name == "gate_up" else matrix._multiply
        launches.append((op, scale_bytes))
        scale_bytes += matrix.w[1].nbytes
    step = 2 * MIB
    pb = bits.view(torch.uint8).reshape(-1)[:step]
    # A shared page is interpreted in both layouts on mixed runs. Limit
    # the byte values so neither interpretation can produce NaN (0x7f).
    if 6 in precision:
        ps = torch.randint(80, 111, (step,), device="cuda", dtype=torch.uint8)
        ps &= 0x7E
    else:
        ps = scales.view(torch.uint8).reshape(-1).repeat(math.ceil(step / scales.nbytes))[:step]
    if name == "gate_up":
        outputs = [_storage(32, 12288) for _ in range(count)]
    else:
        outputs = [(torch.empty((32, n), device="cuda", dtype=torch.half),) for _ in range(count)]

    def run(w, scale):
        stream = torch.cuda.current_stream().cuda_stream
        a, b = (x.data_ptr() for x in m.x)
        for i, out in enumerate(outputs):
            op, offset = launches[i]
            args = (stream, a, b, w + i * bits.nbytes, scale + offset)
            if name == "gate_up":
                check(
                    op(
                        *args,
                        out[0].data_ptr(),
                        out[1].data_ptr(),
                        320.0,
                        m.weight_scale * m.activation_scale,
                    )
                )
            else:
                check(op(*args, out[0].data_ptr(), 32, n, k, m.weight_scale * m.activation_scale))

    with ExitStack() as stack:

        def addresses(pattern, size):
            return [stack.enter_context(region(pattern, size, flag)) for flag in (False, True)]

        regular, small = addresses(pb, count * bits.nbytes)
        fulls, smalls = addresses(ps, scale_bytes)
        ops = {
            "full": partial(run, regular, fulls),
            "repeat_bits": partial(run, small, fulls),
            "repeat_scales": partial(run, regular, smalls),
            "repeat_both": partial(run, small, smalls),
        }
        ref = None
        for label, op in ops.items():
            for tup in outputs:
                for buf in tup:
                    buf.view(torch.uint8).fill_(123 if ref is None else 43)
            op()
            actual = torch.cat(
                [buf.view(torch.uint8).reshape(-1) for tup in outputs for buf in tup]
            )
            if ref is None:
                ref = actual
            elif not torch.equal(actual, ref):
                raise ValueError(f"{name} disagrees at {label}")
        measured = times(ops)
        print(name, {k: round(v["median_ms"], 5) for k, v in measured.items()}, flush=True)
        return {
            "timings": measured,
            "weight_bytes": bits.nbytes * count,
            "scale_bytes": scale_bytes,
            "striped": striped,
            "striped_mlp": striped_mlp,
            "staged": staged,
            "tuned_qkv": tuned_qkv,
            "scale_bits_per_layer": precision,
            "shared_page_bytes": step,
            "identical_bytes": ref.numel(),
        }


@torch.inference_mode()
def main(args):
    torch.manual_seed(5090)
    lib = library(args.work)
    if args.out.exists():
        raise FileExistsError(args.out)
    source = {}
    if args.bandwidth:
        source = json.loads(args.bandwidth.read_bytes())["projection"]
        layouts = {k: source[k]["scale_bits_per_layer"] for k in SHAPES}
    else:
        layouts = {k: [8] * LAYERS for k in SHAPES}
    measurements = {
        k: sample(
            lib,
            k,
            layouts[k],
            striped=source.get(k, {}).get("striped", False),
            striped_mlp=source.get(k, {}).get("striped_mlp", False),
            staged=source.get(k, {}).get("staged", False),
            tuned_qkv=source.get(k, {}).get("tuned_qkv", False),
        )
        for k in SHAPES
    }
    args.out.write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--bandwidth", type=Path, help="Match the verifier scale layout per layer")
    with torch.cuda.stream(torch.cuda.Stream()):
        main(cli.parse_args())

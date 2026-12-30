"""Isolate the context dependence of the target attention kernel.

Use independent, finite synthetic KV buffers for all 36 layers. Prefixes
above 1152 are kernel tests, outside the engine's configured context. The
linear chain is a special case that also admits a FlashAttention control.
"""

import json

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right

from benchmarks.forktree.native import check, pointers
from benchmarks.nvfp4.bandwidth import times
from benchmarks.nvfp4.benchmark import parser
from benchmarks.nvfp4.matrix import _storage, library

N = 36
WIDTH = 32
INVERSE_SCALE = 128.0


def measure(lib, length, q, cache):
    end = length + WIDTH
    pos = torch.arange(length, end, device="cuda")
    tree = torch.zeros((3, WIDTH), dtype=torch.long, device="cuda")
    tree[1].copy_(torch.arange(WIDTH, device="cuda"))
    path = torch.arange(WIDTH, device="cuda", dtype=torch.int32).repeat(WIDTH, 1)
    inputs = [(x, k[:end], v[:end]) for x, (k, v) in zip(q, cache, strict=True)]
    outputs = [_storage(WIDTH, 4096) for _ in inputs]
    mask = causal_lower_right(WIDTH, end)

    def test(paired):
        for (x, k, v), dst in zip(inputs, outputs, strict=True):
            check(lib.tree_pack(*pointers(x, k, v, pos, tree, path, *dst), INVERSE_SCALE, paired))

    def flash():
        for (x, k, v), dst in zip(inputs, outputs, strict=True):
            y = F.scaled_dot_product_attention(
                x.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                attn_mask=mask,
                enable_gqa=True,
            )
            y = y.transpose(1, 2).contiguous()
            check(lib.quantize(*pointers(y, *dst), WIDTH, 4096, INVERSE_SCALE, 0))

    test(0)
    expected = [tuple(t.clone() for t in out) for out in outputs]
    test(1)
    if any(
        not torch.equal(t, b)
        for a, z in zip(outputs, expected, strict=True)
        for t, b in zip(a, z, strict=True)
    ):
        raise ValueError("Different packed results with paired KV tiles")
    stats = times({"paired": lambda: test(1), "separate": lambda: test(0), "flash_chain": flash})
    stats.update(committed_kv_bytes=N * length * 8 * 128 * 2 * 2)
    return stats


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(5090)
    lib = library(args.work)
    lengths = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    q = torch.randn((N, WIDTH, 32, 128), device="cuda", dtype=torch.half)
    cache = torch.randn((N, 2, max(lengths) + WIDTH, 8, 128), device="cuda", dtype=torch.half)
    report = {
        "scope": "36 target attention kernels with FP16 KV and packing for the output projection, synthetic linear chain. No other engine work.",
        "timings": {},
    }
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for n in lengths:
            stats = measure(lib, n, q, cache)
            print(n, {k: round(v["median_ms"], 4) for k, v in stats.items() if isinstance(v, dict)})
            report["timings"][n] = stats
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser(__doc__).parse_args())

"""Same packed NVFP4 data with native scaled_mm and MiniLLM's SM120a kernels.

Time only the matrix products. The fused gate kernel in the actual engine
also computes an activation and prepares the input of the down projection.
"""

import json

import torch
import torch.nn.functional as F

from benchmarks.forktree.engine import REQUEST
from benchmarks.nvfp4.bandwidth import times
from benchmarks.nvfp4.benchmark import parser, prepare_engine, variant


def repack(pair, scale):
    b, f = pair
    r, c = b.shape[:2]
    values = (
        b.view(r, c, 8, 4, 2, 2, 4)
        .permute(0, 5, 2, 1, 4, 3, 6)
        .reshape(r * 16, c * 32)
        .view(torch.float4_e2m1fn_x2)
    )
    factors = f.view(r, c, 8, 2, 4).permute(0, 3, 2, 1, 4).reshape(r * 16, c, 4)
    factors = F.pad(factors, (0, 0, 0, 0, 0, (-r * 16) % 128)).reshape(-1, 4, 32, c, 4)
    factors = factors.permute(0, 3, 2, 1, 4).contiguous().view(torch.float8_e4m3fn)
    return values, [factors.flatten(), torch.tensor(scale, dtype=torch.float, device=f.device)]


def native(x, w):
    a, sa = x
    b, sb = w
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    return F.scaled_mm(
        a,
        b.t(),
        sa,
        recipe,
        sb,
        recipe,
        swizzle_a=layout,
        swizzle_b=layout,
        output_dtype=torch.float16,
    )


def test(mats):
    for m in mats:
        # Use populated inputs for the gate as well, even when a preceding fused kernel bypasses m.x.
        m.project(
            torch.randn((m.rows, m.k), device="cuda", dtype=torch.half) * m.activation_scale * 384.0
        )
    table = [(repack(m.x, m.activation_scale), repack(m.w, m.weight_scale)) for m in mats]
    delta = sq = size = 0
    for m, (x, w) in zip(mats, table, strict=True):
        theirs = native(x, w)[: m.rows].float()
        ours = m._project()[0].float()
        delta += float((ours - theirs).square().sum())
        sq += float(ours.square().sum())
        size += sum(t.nbytes for t in m.w)
    error = (delta / sq) ** 0.5
    print(m.n, m.k, error)
    if not error < 0.003:
        raise ValueError("Check packed layouts")

    def run_custom():
        for mat in mats:
            mat._project()

    def run_stock():
        for t in table:
            native(*t)

    data = times({"torch_scaled_mm": run_stock, "custom_mm": run_custom})
    return dict(data, matrices=len(mats), payload_bytes=size, relative_l2=error)


@torch.inference_mode()
def run(args):
    torch.manual_seed(5090)
    args.policies = ["quick4"]
    engine, weights = prepare_engine(args)
    try:
        m = variant(engine, weights, "quick4", args.pctree)
        m.generate(REQUEST["ids"], 32)
        results = {}
        for typ, layers in (("target", m.target_blocks), ("draft", m.draft_blocks)):
            for name in ("qkv", "out", "gate_up", "down"):
                item = test([getattr(t, name) for t in layers])
                key = typ + "_" + name
                results[key] = item
                print(key, item["custom_mm"]["median_ms"], item["torch_scaled_mm"]["median_ms"])
                args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    finally:
        engine.close()


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser(__doc__).parse_args())

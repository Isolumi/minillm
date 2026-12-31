"""Independent decoding and projection checks for the SM120 NVFP4 experiment."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.nvfp4.matrix import SHAPES, Matrix, library


def unpack(storage, tensor_scale, tiles=None):
    """Invert the register layout, then decode E2M1 with an explicit lookup table."""
    bits, scales = storage
    if tiles is not None:
        bits, scales = bits[tiles], scales[tiles]
    rows, k = bits.size(0) * 16, bits.size(1) * 64
    chunks = bits.view(rows // 16, k // 64, 8, 4, 2, 2, 4)
    packed = chunks.permute(0, 5, 2, 1, 4, 3, 6).reshape(rows, k // 2)
    codes = torch.stack((packed & 15, packed >> 4), -1).long().reshape(rows, -1, 16)
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=bits.device)
    decoded = magnitudes[codes & 7] * torch.where(codes < 8, 1, -1)
    blocks = scales.view(torch.float8_e4m3fn).float().view(rows // 16, k // 64, 8, 2, 4)
    factors = blocks.permute(0, 3, 2, 1, 4).reshape(rows, k // 16, 1)
    return (decoded * factors * tensor_scale).reshape(rows, k)


def relative(x, ref):
    return (x.float() - ref.float()).norm() / ref.float().norm()


@pytest.fixture(scope="module")
def lib():
    path = os.environ.get("MINILLM_NVFP4_WORK")
    if not path or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    return library(Path(path))


@pytest.mark.parametrize("m,n,k", [(m, *s) for m in SHAPES for s in sorted(SHAPES[m])])
@torch.inference_mode()
def test_native_product(lib, m, n, k):
    torch.manual_seed(5090)
    # Include the first, middle and final physical output tiles of every plan.
    tiles = [0, n // 32, n // 16 - 1]
    ix = (
        torch.tensor(tiles, device="cuda")[:, None] * 16 + torch.arange(16, device="cuda")
    ).flatten()
    weight = torch.randn(n, k, dtype=torch.float16, device="cuda")
    mat = Matrix(lib, weight, m, 8.0)
    w = unpack(mat.w, mat.weight_scale, tiles)
    assert relative(w, weight[ix]) < 0.09
    dtype = torch.bfloat16 if m == 15 else torch.float16
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    x[0].zero_()

    def compare(y, original):
        a = unpack(mat.x, mat.activation_scale)
        assert torch.count_nonzero(a[m:]) == 0
        assert relative(a[:m], original) < 0.13
        assert y.shape == (1, m, n) and torch.isfinite(y).all()
        assert relative(y[0, :, ix], a[:m] @ w.T) < 0.001

    y = mat.project(x)
    compare(y, x)
    assert torch.equal(y, mat.streamed().project(x))
    if m == 32 and (n, k) in {(4096, 4096), (6144, 4096), (4096, 12288)}:
        assert torch.equal(y, mat.streamed(parallel=True).project(x))
    else:
        with pytest.raises(ValueError, match="parallel reduction"):
            mat.streamed(parallel=True)
    assert torch.count_nonzero(y[0, 0]) == 0
    if n == 24576:
        gain = torch.rand(k, device="cuda", dtype=dtype)
        residual = torch.randn_like(x)[None] if m == 32 else None
        mat.adaptive = m == 32
        y, total = mat.norm(x[None], gain, residual)
        assert torch.equal(total, x[None] if residual is None else x[None] + residual)
        v = total[0].float()
        compare(y, (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)).to(dtype) * gain)
    elif k == 12288:
        mat.adaptive = m == 32
        z = torch.randn(1, m, k * 2, dtype=torch.float16, device="cuda")
        gate, up = z[0].chunk(2, dim=1)
        compare(mat.gate(z), torch.nn.functional.silu(gate) * up)


@torch.inference_mode()
def test_fused_mlp_matches_intermediate_values_and_output(lib):
    torch.manual_seed(5090)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float16, device="cuda")

    gate = Matrix(lib, sample(24576, 4096) * 0.02, 32, 5.25)
    down = Matrix(lib, sample(4096, 12288) * 0.01, 32, 20.5)
    x, delta = sample(2, 1, 32, 4096)
    x[0, 0].zero_()
    delta[0, 0].zero_()
    gain = sample(4096)
    with pytest.raises(ValueError, match="calibrated"):
        gate.mlp(x, gain, delta, down)

    gate.adaptive = down.adaptive = True
    up, total = gate.norm(x, gain, delta)
    reference = down.gate(up)
    storage = tuple(a.clone() for a in down.x)
    for a in down.x:
        a.fill_(17)
    result, residual = gate.mlp(x, gain, delta, down.streamed(parallel=True))
    assert torch.equal(total, residual)
    for a, b in zip(storage, down.x, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(reference, result)


@pytest.mark.parametrize("start", [1, 113, 114, 412, 1151])
@torch.inference_mode()
def test_draft_attends_to_committed_prefix_and_all_current_slots(lib, start):
    from benchmarks.nvfp4.attention import draft

    torch.manual_seed(5090)
    q = torch.randn(1, 15, 32, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 1184, 8, 128, device="cuda", dtype=torch.bfloat16)
    n = start + 15
    for t in (k, v):
        t[n:] = float("nan")
    pos = torch.arange(15, device="cuda") + start
    got = draft(q, SimpleNamespace(keys=k, values=v), pos)
    keys, values = [t[:n].repeat_interleave(4, dim=1).transpose(0, 1).float() for t in (k, v)]
    score = q.float().transpose(1, 2) @ keys.transpose(1, 2) / 128**0.5
    ref = (score.softmax(-1) @ values).transpose(1, 2)
    assert torch.isfinite(got).all()
    assert relative(got, ref) < 0.005


def test_inverse_cholesky():
    from benchmarks.nvfp4.calibration import factor

    torch.manual_seed(5090)
    x = torch.randn(128, 64)
    x[:, 11] = x[:, 4]  # The undamped Gram matrix is singular.
    h = x.T @ x / len(x)
    h.diagonal().add_(0.01 * h.diagonal().mean())
    r = factor(x)
    assert torch.equal(r.triu(), r)
    torch.testing.assert_close((r.T @ r) @ h, torch.eye(x.size(1)), rtol=1e-4, atol=2e-5)


def test_interleave_is_a_permutation():
    from benchmarks.nvfp4.search import interleave
    from benchmarks.pctree.parallel import COMPACT

    x = torch.arange(COMPACT)
    assert torch.equal(interleave(x).sort().values, x)


@torch.inference_mode()
def test_shortlist_uses_bonus_only_for_selection(lib):
    from benchmarks.nvfp4.search import BUCKETS, KEEP, interleave, shortlist
    from benchmarks.pctree.markov import DEPTH
    from benchmarks.pctree.parallel import COMPACT

    span = COMPACT // BUCKETS
    mapping = interleave(torch.arange(COMPACT, device="cuda"))
    logits = torch.zeros(DEPTH, COMPACT, device="cuda", dtype=torch.bfloat16)
    logits[:, 0::span] = 4
    logits[:, 1::span] = 4  # equal scores break towards the first slot
    logits[:, 2::span] = 10
    bonus = torch.zeros_like(mapping, dtype=logits.dtype)
    bonus[span - 1 :: span] = 20
    ids, values = shortlist(logits, bonus, mapping)
    expected = mapping.view(BUCKETS, span)[:, [-1, 2, 0, 1]]
    assert KEEP == 4
    assert torch.equal(ids, expected.reshape(1, -1).expand_as(ids))
    assert torch.equal(values, logits.new_tensor([0, 10, 4, 4]).repeat(DEPTH, BUCKETS))


@torch.inference_mode()
def test_feedback_reduces_calibration_error(lib):
    import ctypes as C

    from benchmarks.nvfp4.calibration import fit

    feedback = C.CDLL(str(Path(os.environ["MINILLM_NVFP4_WORK"]).resolve() / "feedback.so"))
    feedback.feedback.argtypes = [C.c_void_p] * 6 + [C.c_int] * 5 + [C.c_float]
    torch.manual_seed(5090)
    x = torch.randn(768, 128, device="cuda") @ torch.randn(128, 512, device="cuda")
    w = torch.randn(64, 512, device="cuda", dtype=torch.float16)
    bits, scales, scale = fit(feedback, x, w)
    fitted = unpack((bits, scales), scale.item())
    ordinary = (torch.empty_like(bits), torch.empty_like(scales))
    from benchmarks.forktree.native import check, pointers

    check(lib.quantize(*pointers(w, *ordinary), *w.shape, 1 / scale.item(), 2))
    local = unpack(ordinary, scale.item())
    ref = x @ w.float().T
    assert relative(x @ fitted.T, ref) < relative(x @ local.T, ref) < 0.1


def test_no_native_call_for_invalid_shape():
    with pytest.raises(ValueError, match="Unsupported projection"):
        Matrix(None, torch.zeros(3, 8), 32, 1.0)
    with pytest.raises(ValueError, match="Expected CUDA"):
        Matrix(None, torch.empty(4096, 4096, dtype=torch.float16), 15, 1.0)


def test_speed_factors_account_for_prompt_cost_and_cap_hits():
    from benchmarks.forktree.report import rates
    from benchmarks.nvfp4.report import throughput_factors

    before = rates((12, 10, 12, 4, 8, 0, 0, 0, 0))
    after = rates((16, 6, 15, 3, 3, 0, 0, 0, 0))
    assert throughput_factors(before, after) == pytest.approx(
        {"progress": 5 / 3, "pass_cost": 2, "decode_share": 0.625, "visible_per_decision": 16 / 15}
    )
    with pytest.raises(ValueError, match="throughput"):
        throughput_factors(before, dict(after, tokens_s=100))


def test_compare_permits_different_targets_but_never_different_drafts():
    from benchmarks.forktree.report import signature
    from benchmarks.nvfp4.benchmark import POLICIES
    from benchmarks.nvfp4.report import validate

    def result(token, counts):
        return {
            "index": 1,
            "output_ids": [23, token],
            "terminal_id": 151645,
            "block_lengths": counts,
            "lookup_rounds": [False] * len(counts),
        }

    rows = {
        "compact": [result(1, [1, 1])],
        "draft4": [result(1, [2])],
        "target4": [result(2, [1, 1])],
        "both4": [result(2, [2])],
        "stream4": [result(2, [2])],
        "rank4": [result(3, [2])],
        "light4": [result(3, [2])],
        "quick4": [result(4, [2])],
    }
    control = {"math": {"reply_and_path_sha": signature(rows["compact"]), "input_sha": "one"}}
    run = {
        "policies": {k: POLICIES[k] for k in rows},
        "groups": {"math": {"rows": rows, "input_sha": "one"}},
    }
    assert validate([run], control) == {"math": 1}
    rows["tuned4"] = [result(4, [2])]
    run["policies"]["tuned4"] = POLICIES["tuned4"]
    with pytest.raises(ValueError, match="target decision"):
        validate([run], control)
    rows["tuned4"] = [result(3, [2])]
    rows["stream4"] = [result(3, [2])]
    with pytest.raises(ValueError, match="target decision"):
        validate([run], control)
    rows["stream4"] = [result(2, [2])]
    rows["draft4"] = [result(3, [2])]
    with pytest.raises(ValueError, match="target decision"):
        validate([run], control)
    rows["draft4"] = [result(1, [1])]
    with pytest.raises(ValueError, match="accounting"):
        validate([run], control)
    rows["compact"] = [result(1, [2])]
    with pytest.raises(ValueError, match="control"):
        validate([run], control)


def test_output_basis_matches_optimal_logit_reconstruction():
    from benchmarks.nvfp4.output import factors

    torch.manual_seed(5090)
    x = torch.randn(32, 16)
    w = torch.randn(72, 16)
    a, b = factors(x, w, 9)
    actual = (x @ a) @ (w @ b).T
    u, s, v = torch.linalg.svd(x @ w.T, full_matrices=False)
    expected = (u[:, :9] * s[:9]) @ v[:9]
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="Invalid output"):
        factors(x, w, 17)


@torch.inference_mode()
def test_top32_global_ties_partial_tile_and_sign(lib):
    from benchmarks.forktree.native import VOCAB, WIDTH
    from benchmarks.nvfp4.output import top32

    torch.manual_seed(5090)
    x = torch.randn((WIDTH, VOCAB), device="cuda", dtype=torch.float16)
    x[0].zero_()
    x[0, 1::2] = -0.0
    x[1, -32:] = 300.0
    x[2] = torch.linspace(-100, -1, VOCAB, device="cuda")
    x[3] = -x[2]
    x[4, 317::4096] = 100.0
    x[5, 23::256] = 90.0
    # Large clusters of candidates in one stripe stress the threshold.
    x[6, torch.arange(VOCAB, device="cuda") % 512 == 0] = 200.0
    expected = x.argsort(stable=True, descending=True)[:, :32].int()
    assert torch.equal(top32(lib, x), expected)
    with pytest.raises(ValueError, match="Expected CUDA shape"):
        top32(lib, x[:1])


@torch.inference_mode()
def test_rerank_breaks_ties_by_vocabulary_id(lib):
    from benchmarks.forktree.native import VOCAB, WIDTH
    from benchmarks.nvfp4.output import choose

    x = torch.zeros((WIDTH, 4096), dtype=torch.float16, device="cuda")
    logits = torch.full((WIDTH, VOCAB), -1.0, dtype=torch.float16, device="cuda")
    logits[:, :32] = torch.arange(32, device="cuda")
    # All selected IDs are in [0, 31]. The largest two reranked scores tie.
    head = torch.zeros((32, 4096), dtype=x.dtype, device=x.device)
    head[[9, 28], 7] = 2.0
    x[:, 7] = 1.0
    x[0, 7] = 0.0
    ids = choose(lib, x, logits, head)
    assert ids.tolist() == [0] + [9] * (WIDTH - 1)


def test_perfect_stopping_uses_only_reachable_pass_boundaries():
    from benchmarks.nvfp4.headroom import perfect_stopping
    from benchmarks.pctree.diagnostics.headroom import replay

    # Taking two now misses a long path available one step later.
    paths = [([1, 42], 0), ([1, 5, 9], 0), ([], 0), ([], 0), ([], 0)]
    assert replay(paths, 32) == 4
    assert perfect_stopping(paths) == 2
    assert perfect_stopping([([], 3), ([], 0), ([], 0)]) == 1
    assert perfect_stopping([]) == 0


def test_price_wider_passes_at_the_measured_decode_budget():
    from benchmarks.nvfp4.headroom import price

    example = {"passes": {32: 5, 64: 4}, "perfect_stopping_passes": 5}
    rows = [{"ttft_ms": 5, "total_ms": 25, "block_lengths": [2] * 5, "output_ids": list(range(10))}]
    cost = price(example, rows)
    assert cost["width"][32] == cost["perfect_stopping"]
    assert cost["width"][32]["tokens_s_at_unchanged_pass_time"] == 400
    assert cost["width"][64]["break_even_ms_per_pass"] == 5
    assert cost["width"][64]["extra_us_per_pass_at_break_even"] == 1000
    assert cost["width"][64]["tokens_s_at_unchanged_pass_time"] == 10000 / 21
    with pytest.raises(ValueError, match="pass count"):
        price(example, [dict(rows[0], block_lengths=[2] * 4)])


def test_phases_include_copies_and_count_all_context_buckets():
    from benchmarks.nvfp4.phases import breakdown

    step = {"propose": 1.0, "verify": 3.0, "draft_features": 0.25, "commit": 0.05}
    stats = breakdown([(127, 1, False, step), (128, 3, True, dict(step, propose=0.0))])
    assert stats["all"]["copies"] == 1
    assert stats["all"]["decisions_per_pass"] == 2.0
    assert stats["all"]["gpu_ms"] == pytest.approx(3.8)
    assert stats["all"]["verify_fraction"] == pytest.approx(3 / 3.8)
    assert stats["by_context"]["0-127"]["passes"] == 1
    assert stats["by_context"]["128-255"]["passes"] == 1
    assert stats["all"]["gpu_ms_per_decision"] == pytest.approx(1.9)
    assert stats["all"]["gpu_ms_percentiles"]["p95"] == pytest.approx(4.25)
    assert stats["by_progress"]["1-1"]["milliseconds"]["propose"] == 1
    assert stats["by_progress"]["prompt_copy"]["passes"] == 1

    lengths = [1, 2, 4, 5, 8, 9, 16, 17, 32]
    groups = breakdown([(100, n, False, step) for n in lengths])["by_progress"]
    assert [g["passes"] for g in groups.values()] == [1, 2, 2, 2, 2]
    assert groups["17-32"]["gpu_ms_per_decision"] == pytest.approx(8.6 / 49)
    with pytest.raises(ValueError, match="number of decisions"):
        breakdown([(100, 33, False, step)])


def test_prompt_graphs_reject_unsupported_lengths_before_allocating():
    from benchmarks.nvfp4 import prefill

    with pytest.raises(ValueError):
        prefill.PromptGraphs(SimpleNamespace(prompt_gate=32), 15, 16)


def test_prompt_graphs_replay_all_lengths_when_upload_is_unavailable():
    from benchmarks.nvfp4 import prefill

    calls = []
    graphs = {n: (SimpleNamespace(replay=lambda n=n: calls.append(n)), None) for n in (18, 17, 16)}
    prefill._prime_graphs(graphs, None)
    assert calls == [18, 17, 16]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prompt_graphs_require_exact_length_and_read_the_current_input(monkeypatch):
    from benchmarks.nvfp4 import prefill

    warmups = []
    runs = torch.zeros(20, device="cuda", dtype=torch.int)

    def tiny(p, ids, *, fuse=False, packed=None, attention=None):
        if not torch.cuda.is_current_stream_capturing():
            warmups.append(ids.size(1))
        runs[ids.size(1)].add_(1)
        return ids[0].sum() + (1000 if fuse else 0) + (10 if attention is not None else 0)

    monkeypatch.setattr(prefill, "_prompt", tiny)
    p = SimpleNamespace(prompt_gate=32)
    p.prompt_graphs = prefill.PromptGraphs(p, 16, 18)
    assert warmups == [18]
    # Capture records work without executing it. The first graph must
    # also run once before traffic, even if every graph was uploaded.
    uploads = hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph_exec")
    assert runs[16:19].tolist() == ([0, 0, 2] if uploads else [1, 1, 2])
    for count, token in [(16, 3), (18, 5), (17, 9), (16, 4), (17, 6), (19, 2), (15, 7)]:
        expected = token * count + (1000 if 16 <= count <= 18 else 0)
        assert prefill.prefill(p, [token] * count) == expected
    assert warmups == [18, 19, 15]
    assert prefill.prefill(p, [1] * 16, packed={}) == 16
    assert prefill.prefill(p, [1] * 16, attention=tiny) == 26


@pytest.mark.parametrize("rows", [16, 57, 192])
@torch.inference_mode()
def test_prefill_restores_fp16_rounding_at_each_boundary(lib, rows):
    from benchmarks.forktree import kernels as K
    from benchmarks.nvfp4 import prefill
    from minillm.kernels.triton.rmsnorm import rmsnorm

    torch.manual_seed(5090)
    x = torch.randn((1, rows, 4096), device="cuda", dtype=torch.float16)
    x[:, 0, :].zero_()
    w = torch.randn(4096, device="cuda", dtype=x.dtype)
    q, s = K.per_row(rmsnorm(x, w)[0])
    values, scale = prefill.normalized(x, w)
    assert torch.equal(values.view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(scale, s)
    y = torch.randn((rows, 4096), device="cuda") * 240
    expected = (y * s).half()[None] + x
    assert torch.equal(prefill.restore(y, s, x), expected)
    residual, (quant, scales) = prefill.restore_pack(y, s, x, w)
    values, factors = prefill.normalized(expected, w)
    assert torch.equal(residual, expected)
    assert torch.equal(quant.view(torch.uint8), values.view(torch.uint8))
    assert torch.equal(scales, factors)
    y = torch.randn((rows, 24576), device="cuda") * 240
    gate, up = (y * s).half().chunk(2, dim=1)
    expected = torch.nn.functional.silu(gate) * up
    assert torch.equal(prefill.restore(y, s, gate=True)[0], expected)
    packed, factors = prefill.gate_rows(y, s, 32)
    original, scales = K.per_row(expected)
    assert torch.equal(packed.view(torch.uint8), original.view(torch.uint8))
    assert torch.equal(factors, scales)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@torch.inference_mode()
def test_prefill_gate_shares_a_single_scale_across_three_groups(lib, dtype):
    from benchmarks.forktree import kernels as K
    from benchmarks.nvfp4 import prefill

    # Move the row maximum to both edges of each group. Leave one all-zero row.
    cols = [0, 4095, 4096, 8191, 8192, 12287]
    y = torch.ones((len(cols) + 1, 24576), device="cuda", dtype=dtype)
    y[:-1, 12288:] *= -0.5
    for row, col in enumerate(cols):
        y[row, col + 12288] = (-1) ** row * 8
    y[-1].zero_()
    factors = torch.linspace(0.5, 1.5, len(y), device="cuda")[:, None]
    gate, up = (y * factors).half().chunk(2, 1)
    gold, scale = K.per_row(torch.nn.functional.silu(gate) * up)
    packed, got = prefill.gate_rows(y, factors, 32)
    assert torch.equal(got, scale)
    assert torch.equal(packed.view(torch.uint8), gold.view(torch.uint8))


@torch.inference_mode()
def test_scaled_qkv_matches_original_cache_and_queries(lib):
    from benchmarks.forktree import kernels as K
    from benchmarks.forktree.engine import Cache
    from minillm.attention import angles

    torch.manual_seed(5090)
    pos = torch.arange(93, device="cuda")
    rot = angles(pos, torch.float16)
    scales = torch.rand((len(pos), 1), device="cuda") * 0.01
    z = torch.randn((1, len(pos), 6144), device="cuda") * 500
    weights = {
        k + "_norm.weight": torch.randn(128, dtype=torch.float16, device="cuda") for k in ("q", "k")
    }
    caches = [
        Cache(*torch.empty((2, len(pos), 8, 128), dtype=torch.float16, device="cuda"))
        for _ in range(2)
    ]
    q = K.qkv((z * scales).half(), weights, rot, pos, caches[0])
    fused = K.qkv(z, weights, rot, pos, caches[1], row_scale=scales)
    assert torch.equal(q, fused)
    assert torch.equal(caches[0].keys, caches[1].keys)
    assert torch.equal(caches[0].values, caches[1].values)


@torch.inference_mode()
def test_native_qk_rotation_uses_tree_depth_and_physical_cache_slots(lib):
    from benchmarks.forktree.engine import SPAN, Cache
    from benchmarks.forktree.kernels import qkv
    from minillm.attention import angles

    torch.manual_seed(5090)

    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float16)

    m = Matrix(lib, sample(6144, 4096), 32, 8.0)
    weights = {k + "_norm.weight": sample(128) for k in ("q", "k")}
    bits = torch.randint(256, (256, 64, 512), dtype=torch.uint8, device="cuda")
    original_bits = bits.clone()
    for start in [0, 95, SPAN - 32]:
        # Repeated logical positions on siblings, distinct physical slots.
        slots = start + torch.randperm(32, device="cuda")
        rot = angles(start + torch.arange(32, device="cuda") // 3, torch.float16)
        for magnitude in (0.001, 1, 50):
            x = sample(1, 32, 6144) * magnitude
            original = sample(2, SPAN, 8, 128)
            expected = Cache(*original)
            a = qkv(x, weights, rot, slots, expected)
            for preview in (None, bits):
                m.output_bits = preview
                got = Cache(*original.clone())
                b = m.rotate(x, weights, rot, slots, got)
                for src, dst in [(a, b), (expected.keys, got.keys), (expected.values, got.values)]:
                    assert torch.equal(src.view(torch.int16), dst.view(torch.int16))
    assert torch.equal(bits, original_bits)
    m.output_bits = bits[:1]
    with pytest.raises(ValueError, match="shape"):
        m.rotate(x, weights, rot, slots, got)

    with pytest.raises(ValueError, match="shape"):
        m.rotate(x[:, :16], weights, rot, slots, got)


@pytest.mark.parametrize("prefix_tiles", [False, True])
@torch.inference_mode()
def test_tiled_attention_reads_only_visible_positions_and_preserves_branch_order(lib, prefix_tiles):
    from benchmarks.forktree.engine import CONTEXT, SPAN
    from benchmarks.forktree.kernels import paths

    torch.manual_seed(5090)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float16, device="cuda")

    m = Matrix(lib, sample(4096, 4096), 32, 8.0)
    q = sample(1, 32, 32, 128)
    idx = torch.arange(32, device="cuda")
    # Two separate branches with alternating physical slots and a shared root.
    parent = [0, 0] + list(range(30))
    ancestors = [[0]]
    for i in range(1, 32):
        ancestors.append(ancestors[parent[i]] + [i])
    tree = torch.tensor(
        [[0] * 32, [len(a) - 1 for a in ancestors], [sum(1 << j for j in a) for a in ancestors]],
        device="cuda",
    )
    path = paths(tree)
    full = torch.tensor(
        [[0] * 32, list(range(32)), [(2 << r) - 1 for r in range(32)]], device="cuda"
    )
    shared = m.streamed(parallel=True)
    shared.share_ancestors = True
    shared.prefix_tiles = prefix_tiles
    chain = paths(full)
    for start in (0, 1, 15, 16, 63, 64, 79, 80, 81, 143, 144, 189, CONTEXT):
        pos = idx + start
        key, value = sample(2, SPAN, 8, 128)
        for a in (key, value):
            a[start + 32 :].fill_(float("nan"))
        cache = SimpleNamespace(keys=key, values=value)
        m.attend(q, cache, pos, tree, path)
        single = [t.clone() for t in m.x]
        m.attend(q, cache, pos, tree, path, paired=True)
        for a, b in zip(single, m.x, strict=True):
            assert torch.equal(a, b)
        shared.attend(q, cache, pos, tree, path, paired=True)
        for a, b in zip(single, shared.x, strict=True):
            assert torch.equal(a, b)
        packed = unpack(m.x, m.activation_scale)
        assert torch.isfinite(packed).all()
        # PyTorch reference with an explicit boolean mask and FP32 reduction.
        allowed = torch.ones((32, start + 32), dtype=torch.bool, device="cuda")
        allowed[:, start:] = (tree[2, :, None] >> idx[None, :]) & 1
        k, v = [
            x[: start + 32].float().transpose(0, 1).repeat_interleave(4, 0) for x in (key, value)
        ]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[0].float().transpose(0, 1), k, v, attn_mask=allowed
        )
        assert relative(packed, ref.transpose(0, 1).reshape(32, 4096)) < 0.11

        # Repack each branch as a linear chain. Both the cached prefix and the
        # reduction order must be identical even across a 16-key tile boundary.
        for last in (30, 31):
            rows = ancestors[last]
            n = len(rows)
            kv = []
            for source in (key, value):
                t = source.clone()
                t[start : start + n] = source[pos[rows]]
                t[start + n :].fill_(0)
                kv.append(t)
            qs = torch.zeros_like(q)
            qs[0, :n] = q[0, rows]
            linear = SimpleNamespace(keys=kv[0], values=kv[1])
            m.attend(qs, linear, pos, full, None, paired=True)
            expected = [a.clone() for a in m.x]
            assert torch.equal(packed[rows], unpack(m.x, m.activation_scale)[:n])
            for address in (None, chain):
                shared.attend(qs, linear, pos, full, address, paired=True)
                for a, b in zip(expected, shared.x, strict=True):
                    assert torch.equal(a, b)


@torch.inference_mode()
def test_bucket_ids_restore_original_vocabulary_indices_and_tie_order(lib):
    from benchmarks.forktree.native import VOCAB, WIDTH
    from benchmarks.nvfp4.output import BUCKETS, KEEP, STRIDE, bucket_ids

    torch.manual_seed(5090)
    x = torch.randn((WIDTH, VOCAB), device="cuda", dtype=torch.float16)
    x[0].fill_(-4.0)
    x[1, ::2] = 0.0
    x[1, 1::2] = -0.0
    x[2, ::13] = 1.0e-6
    x[2, 1::13] = -1.0e-6
    x[3].fill_(-65504.0)
    span = VOCAB // BUCKETS
    perm = torch.arange(VOCAB, device="cuda") * STRIDE % VOCAB
    assert len(perm.unique()) == VOCAB
    local = x.view(WIDTH, BUCKETS, span).argsort(dim=-1, descending=True, stable=True)[:, :, :KEEP]
    expected = perm[local + torch.arange(BUCKETS, device="cuda")[None, :, None] * span]
    assert torch.equal(bucket_ids(x), expected.view(WIDTH, -1).int())


def test_adaptive_width_oracle_prices_only_preexisting_draft_paths():
    from benchmarks.nvfp4.headroom import best_width_cost

    # Width 16 loses the second token. If a wider pass costs less than
    # a pair of 16-slot passes, pay for one wider pass. Copy stays fixed.
    entries = [([1, 16], 0), ([], 0), ([], 0), ([], 2), ([], 0)]
    assert best_width_cost(entries, {16: 0.95, 32: 1.0}) == 2.0
    assert best_width_cost(entries, {16: 0.95, 32: 2.0}) == pytest.approx(2.9)


def test_dense_head_is_exhaustive_and_breaks_ties_by_token_index():
    from benchmarks.nvfp4.causal import DenseHead

    if not torch.cuda.is_available():
        pytest.skip("CUDA FP32 GEMM output required")
    h = torch.zeros(32, 128, device="cuda", dtype=torch.float16)
    w = torch.zeros(1536, 128, device="cuda", dtype=h.dtype)
    h[1:, 0] = 1
    w[-2:, 0] = 2
    ids = DenseHead._score(SimpleNamespace(head=w), h)
    assert ids.tolist() == [0] + [1534] * 31


def test_basis_balance_and_orthogonal_mix_preserve_the_estimated_logits():
    from benchmarks.nvfp4.draft_basis import balanced_factors
    from benchmarks.nvfp4.output import factors

    torch.manual_seed(5090)
    x = torch.randn(4, 15, 32)
    w = torch.randn(97, 32)
    a, b = balanced_factors(x, w, 16)
    weighted = x.clone()
    weighted[:, :4] *= 1.5
    left, right = factors(weighted.flatten(0, 1), w, 16)
    torch.testing.assert_close(
        (x @ a) @ (w @ b).T, (x @ left) @ (w @ right).T, atol=2e-5, rtol=2e-5
    )


@torch.inference_mode()
def test_proposal_shortlist_is_rescored_before_the_parent_adjustment(lib):
    from benchmarks.nvfp4.search import BucketSearch, interleave, shortlist
    from benchmarks.pctree.markov import DEPTH, RANK
    from benchmarks.pctree.parallel import COMPACT

    torch.manual_seed(5090)
    mapping = interleave(torch.arange(COMPACT, device="cuda"))
    values = torch.randn(DEPTH, COMPACT, dtype=torch.bfloat16, device="cuda")
    hidden = torch.randint(0, 2, (DEPTH, 4096), device="cuda").bfloat16()
    # The shortlist may cover any of the 98,304 candidate rows.
    head = torch.zeros((COMPACT, 4096), device="cuda", dtype=torch.float16)
    head[:, 0] = (mapping % 89).half()
    root = torch.zeros((1, 15), device="cuda", dtype=torch.long)
    weights = torch.zeros((2, COMPACT, RANK), device="cuda", dtype=torch.bfloat16)
    bonus = torch.zeros(COMPACT, device="cuda", dtype=values.dtype)
    s = SimpleNamespace(mapping=mapping, weights=weights, bonus=bonus)
    _, ids, scores, adjust = BucketSearch.candidates(s, root, (values, hidden, head))
    expected_ids, _ = shortlist(values, bonus, mapping)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(scores, (hidden[:, :1] * head[ids, 0]).bfloat16())
    assert torch.count_nonzero(adjust) == 0


def test_conditional_ranks_use_the_actual_parent_and_stable_shortlist_order():
    from benchmarks.nvfp4.coverage import ranks

    seq = torch.tensor([0, 2, 1, 2, 0])
    ids = torch.tensor([[[1, 2], [1, 2]], [[1, 2], [1, 0]]])
    base = torch.tensor([[[0, 0], [0, 0]], [[1, 2], [1, 2]]], dtype=torch.bfloat16)
    left = torch.tensor([[1], [0], [-1]], dtype=torch.bfloat16)
    right = torch.tensor([[0], [0], [2]], dtype=torch.bfloat16)
    plain, conditional = ranks(seq, ids, base, (left, right))
    assert plain == [[2, 1], [2, 0]]
    assert conditional == [[1, 1], [1, 0]]


def test_conditional_coverage_does_not_grant_a_free_final_token_or_break_prompt_copy():
    from benchmarks.nvfp4.coverage import Coverage, count_paths, profile

    trace = [([], 0), ([1], 0), ([], 2), ([], 0), ([], 0)]
    ranks = [[2, 0, 1, 1], [1, 0, 1], [1, 1], [1], []]
    assert count_paths(trace, ranks, top=1) == 3
    assert count_paths(trace, ranks, top=2) == 3
    assert count_paths(trace, ranks, rescue=2) == 3
    assert count_paths(trace, ranks) == 1
    obs = Coverage()
    obs.add(trace, {"block_lengths": [1, 2, 1, 1]}, ranks, ranks, 512)
    stats = profile([obs])
    assert stats["miss_rank"] == {"missing": 1, "1": 1, "2": 1}
    assert stats["miss_rank_at_first_edge"] == {"1": 1, "2": 1}
    assert stats["hypothetical_decisions_per_pass"]["perfect_15"] == 5


def test_queued_replay_stops_at_copy_boundaries_and_respects_scratch_capacity():
    from benchmarks.forktree.engine import SPAN
    from benchmarks.nvfp4.host import BURST, burst

    copies = [False] * 100
    assert burst(copies, 2, 24) == 2 + BURST
    copies[5] = copies[9] = True
    assert burst(copies, 2, 24) == 5
    assert burst(copies, 5, 24) == 9
    assert burst(copies, 5, SPAN - 32) == 6
    with pytest.raises(ValueError):
        burst(copies, 5, SPAN - 31)


def test_teacher_forced_scores_keep_shortlist_misses_separate_from_quantization():
    from benchmarks.nvfp4.language import scores

    left = torch.tensor([[2, 1, 0], [0, 1, 2]], dtype=torch.float32)
    labels = torch.tensor([0, 2])
    measured = scores(left, left.clone(), labels, torch.tensor([0, 1]))
    assert measured[0] == measured[1]
    assert measured[2:].tolist() == [0, 2, 2, 1, 2, 1, 1]
    changed = scores(left, -left, labels, torch.tensor([2, 0]))
    assert changed[1] > changed[0]
    assert changed[2] > 0
    assert changed[3:].tolist() == [2, 0, 0, 0, 0, 0]


def test_prefill_plan_uses_only_swept_projection_shapes_and_prompt_lengths():
    from benchmarks.nvfp4.prompt_plans import tile

    assert tile(100, 6144, 4096) == 15
    assert tile(87, 6144, 4096) is None
    assert tile(129, 6144, 4096) is None
    assert tile(101, 24576, 4096) == 20
    assert tile(129, 24576, 4096) == 18
    assert tile(129, 4096, 12288) == 15
    assert tile(128, 4096, 12288) is None
    assert tile(80, 4096, 4096) == 15
    assert tile(128, 4096, 6144) is None
    assert tile(79, 4096, 4096) is None
    assert tile(193, 4096, 4096) is None


def test_extended_plans_cover_only_measured_projection_ranges():
    from benchmarks.forktree.native import CONTEXT
    from benchmarks.nvfp4.benchmark import POLICIES
    from benchmarks.nvfp4.prompt_plans import LAST, LONG_TILES, LONGEST, tile

    assert LONGEST == CONTEXT - 1
    assert POLICIES["extended4"] == dict(POLICIES["qkv4"], prompt_last=LONGEST)
    for shape, intervals in LONG_TILES.items():
        previous = LAST
        for lo, hi, value in intervals:
            assert previous < lo <= hi <= LONGEST
            assert tile(lo, *shape) == tile(hi, *shape) == value
            previous = hi
        assert tile(CONTEXT, *shape) is None
        assert tile(242, *shape) is None
    assert tile(224, 6144, 4096) == 18
    assert tile(512, 4096, 12288) == 19
    assert tile(897, 6144, 4096) == 18
    assert tile(1024, 4096, 4096) == 20
    assert tile(1025, 6144, 4096) is None
    assert tile(1088, 24576, 4096) == 20
    assert tile(1089, 24576, 4096) is None
    assert tile(1151, 4096, 4096) == 20
    assert tile(1151, 6144, 4095) is None


@pytest.mark.parametrize(
    "normalize,gate,refine",
    [(False, False, False), (True, False, False), (True, False, True), (False, True, True)],
)
@torch.inference_mode()
def test_prompt_row_layout_matches_the_decoder(lib, normalize, gate, refine):
    from benchmarks.nvfp4.diagnostics.prefill4 import Product, packer
    from benchmarks.nvfp4.diagnostics.products import repack

    torch.manual_seed(5090)
    k = 12288 if gate else 4096
    weight = torch.randn(4096, k, device="cuda", dtype=torch.half)
    proj = Matrix(lib, weight, 32, 16.0)
    proj.adaptive = refine
    encode = packer(Path(os.environ["MINILLM_NVFP4_WORK"]))
    packed = Product(encode, proj, peak=0.0)
    x = torch.randn(1, 32, 2 * k if gate else k, device="cuda", dtype=torch.half)
    w = torch.ones(4096, device="cuda", dtype=x.dtype) if normalize else None
    if gate:
        ref = proj.gate(x)
    elif normalize:
        ref, _ = proj.norm(x, w, torch.zeros_like(x) if refine else None)
    else:
        ref = proj.project(x[0])

    # Undo the decoder's register-order permutation independently. Include
    # both partial MMA tiles and the first row of the next scale tile.
    values, (scales, _) = repack(proj.x, proj.activation_scale)
    bits = values.view(torch.uint8)
    sf = scales.view(torch.uint8).view(-1, 32, 4, 4)[:, :, 0]
    for length in (1, 17, 32, 33, 127, 128, 129):
        repeat = (length + 31) // 32
        data = x.repeat(1, repeat, 1)[:, :length]
        v, (s, _) = packed.pack(data, w, gate=gate)
        actual = v.view(torch.uint8)
        assert torch.equal(actual[:length], bits.repeat(repeat, 1)[:length])
        assert not actual[length:].count_nonzero()
        scale = s.view(torch.uint8).view(-1, k // 64, 32, 4, 4)
        scale = scale.permute(0, 3, 2, 1, 4).reshape(-1, k // 16)
        expected = sf.transpose(0, 1).reshape(32, -1)
        assert torch.equal(scale[:length], expected.repeat(repeat, 1)[:length])
        assert not scale[length:].count_nonzero()
    y = packed(x, w, gate=gate)
    assert relative(y, ref) < 0.004
    tuned = Product(encode, proj, peak=10728)
    assert tuned.scale == pytest.approx(1.5 * 10728 / (448 * 6))
    assert proj.activation_scale == packed.scale


@pytest.mark.parametrize("n,k", [(4096, 4096), (6144, 4096), (4096, 12288), (24576, 4096)])
def test_six_bit_layout_and_full_matrix_fallback(n, k):
    from benchmarks.nvfp4.matrix import pack_six

    gen = torch.Generator().manual_seed(5090)
    shape = (n // 16, k // 64, 64)
    x = torch.randint(64, 128, shape, dtype=torch.uint8, generator=gen)
    before = x.clone()
    y = pack_six(x, n, k)
    assert y.nbytes * 4 == 3 * x.nbytes
    assert torch.equal(x, before)
    # Read tiles by their CTA addresses, including both ends and the
    # gate/up split. Decode the two nibbles independently of CUDA.
    for row in (0, 1, n // 32 - 1, n // 32, n // 16 - 1):
        for col in (0, 1, k // 64 - 1):
            if n == 24576:
                pair = (row % (n // 32)) * (k // 64) + col
                slot = row // (n // 32)
                a = y[pair, slot:16:2]
            else:
                if n == 6144:
                    pair = (row * (k // 64) + col) // 2
                    slot = col % 2
                else:
                    pair = (row // 2) * (k // 64) + col
                    slot = row % 2
                a = y[pair, slot * 8 : (slot + 1) * 8]
            b = (y[pair, 16:] >> (4 * slot)) & 15
            decoded = torch.cat([64 + (a % 64), 64 + (a >> 6) + 4 * b], dim=1)
            assert torch.equal(decoded.flatten(), x[row, col])
    for code in (0, 63, 128, 255):
        x[-1, -1, -1] = code
        assert pack_six(x, n, k) is None
    with pytest.raises(ValueError, match="tiled"):
        pack_six(x.float(), n, k)


@pytest.mark.parametrize("n,k", [(4096, 4096), (6144, 4096), (4096, 12288), (24576, 4096)])
@torch.inference_mode()
def test_six_bit_projections_keep_fp16_or_packed_outputs(lib, n, k):
    torch.manual_seed(5090)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float16, device="cuda")

    m = Matrix(lib, sample(n, k) * 0.02, 32, 5.25).streamed(parallel=n != 24576)
    # Exercise the full finite range including group, tile and plane boundaries.
    m.w[1].random_(64, 127)
    x = sample(32, k)
    if n == 24576:
        gain, residual = sample(k), sample(1, 32, k)
        down = Matrix(lib, sample(4096, 12288) * 0.01, 32, 20.5)
        m.adaptive = down.adaptive = True

    def capture(view):
        if n != 24576:
            return [view.project(x)]
        out, total = view.mlp(x[None], gain, residual, down)
        return [out, total, *(part.clone() for part in down.x)]

    base = capture(m)
    packed = m.streamed(parallel=n != 24576)
    packed.compact_scales()
    assert packed.scale_bits == 6 and m.scale_bits == 8
    assert packed.w[0].data_ptr() == m.w[0].data_ptr()
    assert all(
        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in zip(base, capture(packed), strict=True)
    )
    with pytest.raises(ValueError, match="original"):
        packed.streamed()
    if k == 12288:
        packed.stripe_down()
        assert packed.striped and not m.striped
        assert torch.equal(capture(packed)[0].view(torch.uint8), base[0].view(torch.uint8))
        with pytest.raises(ValueError, match="unstriped"):
            packed.stripe_down()
    if n == 6144:
        residual, gain = sample(1, 32, k), sample(k)
        for mat in (m, packed):
            for skip in (None, residual):
                mat.prefetch_qkv = False
                expected = [t.clone() for t in (*mat.norm(x[None], gain, skip), *mat.x)]
                mat.prefetch_qkv = True
                actual = [*mat.norm(x[None], gain, skip), *mat.x]
                assert all(
                    torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    for a, b in zip(actual, expected, strict=True)
                )
            mat.prefetch_qkv = False
    if n == 24576:
        packed.prefetch_gate = True
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(base, capture(packed), strict=True)
        )
        m.prefetch_gate = True
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(base, capture(m), strict=True)
        )
    else:
        # Guard the prefetch offsets into the 48 MiB pair of matrices.
        if k == 4096:
            if n != 6144:
                m.prefetch_qkv = True
                with pytest.raises(ValueError, match="QKV prefetch"):
                    m.norm(x[None], sample(4096), sample(1, 32, k))
                m.prefetch_qkv = False
            m.prefetch_gate = True
            with pytest.raises(ValueError, match="Gate prefetch"):
                m.norm(x[None], sample(4096))
    m.w[1][-1, -1, -1] = 63
    old = m.w
    m.compact_scales()
    assert m.w is old and m.scale_bits == 8


@torch.inference_mode()
def test_bf16_draft_fusions_keep_residual_and_activation_rounding(lib):
    from benchmarks.nvfp4.spine import _unit

    torch.manual_seed(5090)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float16, device="cuda")

    gate = Matrix(lib, sample(24576, 4096) * 0.02, 32, 5.25)
    down = Matrix(lib, sample(4096, 12288) * 0.01, 32, 20.5).streamed(parallel=True)
    # Ensure the same operands are eligible for both scale layouts.
    for m in (gate, down):
        m.w[1].clamp_(64, 126)
    x = sample(1, 32, 4096).bfloat16()
    att = sample(1, 32, 4096)
    x[0, 0].zero_()
    att[0, 0].zero_()
    gain = sample(4096).bfloat16()
    total = x + att.bfloat16()
    up, _ = gate.norm(total, gain)
    reference = down.gate(up)
    packed = [t.clone() for t in down.x]
    for t in down.x:
        t.fill_(0x55)
    delta, y = gate.mlp(x, gain, att, down)
    assert torch.equal(total, y)
    assert torch.equal(delta, reference)
    assert all(torch.equal(a, b) for a, b in zip(packed, down.x, strict=True))
    # Draft and target use different rounding on both sides of SwiGLU.
    gate.prefetch_gate = True
    for compact in (False, True):
        if compact:
            gate.compact_scales()
            down.compact_scales()
            assert gate.scale_bits == down.scale_bits == 6
            down.stripe_down()
        for t in down.x:
            t.fill_(0x55)
        proposal, residual = gate.mlp(x, gain, att, down)
        assert torch.equal(residual, total)
        assert torch.equal(proposal, reference)
        assert all(torch.equal(a, b) for a, b in zip(packed, down.x, strict=True))
    updated = total + reference.bfloat16()
    units = [torch.empty_like(total) for _ in range(2)]
    scales = [torch.empty(32, device="cuda") for _ in range(2)]
    _unit[(32,)](updated, units[0], scales[0], num_warps=8)
    _unit[(32,)](y, units[1], scales[1], delta, num_warps=8)
    assert torch.equal(updated, y)
    assert torch.equal(units[0], units[1])
    assert torch.equal(scales[0], scales[1])


def test_down_stripes_move_weight_and_scale_tiles_together():
    from benchmarks.nvfp4.matrix import stripe_down

    rng = torch.Generator().manual_seed(5090)
    w = torch.randint(0, 256, (256, 192, 512), dtype=torch.uint8, generator=rng)
    s = torch.randint(0, 256, (128 * 192, 24, 4), dtype=torch.uint8, generator=rng)
    new_w, new_s = stripe_down(w, s)
    assert new_w.shape == w.shape and new_s.shape == s.shape
    # Physical index used for each output block and K tile by accumulate().
    block = torch.arange(128)[:, None]
    tile = torch.arange(192)[None, :]
    pos = (tile // 16 * 128 + block) * 16 + tile % 16
    assert torch.equal(new_s[pos], s.view(128, 192, 24, 4))
    for side in (0, 1):
        assert torch.equal(new_w.view(-1, 512)[2 * pos + side], w[side::2])
    with pytest.raises(ValueError, match="down projection"):
        stripe_down(w[:, :-1], s)
    with pytest.raises(ValueError, match="down projection"):
        stripe_down(w, s[1:])


@torch.inference_mode()
def test_comparison_shares_only_the_same_immutable_weight_layout(lib):
    from benchmarks.nvfp4.matrix import Layouts

    layouts = Layouts()
    weight = torch.randn(4096, 12288, device="cuda", dtype=torch.float16)
    original = Matrix(lib, weight, 32, 5.25)
    original.w[1].random_(64, 127)
    left, right, independent = [original.streamed(parallel=True) for _ in range(3)]
    for matrix in (left, right):
        matrix.compact_scales(layouts)
    independent.compact_scales(Layouts())
    assert left.w[1] is right.w[1] and independent.w[1] is not right.w[1]
    left.stripe_down(layouts)
    assert not right.striped and right.w[0] is original.w[0]
    right.stripe_down(layouts)
    assert left.w[0] is right.w[0] and left.w[1] is right.w[1]
    assert left.w[0] is not original.w[0]
    assert original.scale_bits == 8 and not original.striped


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_first_qkv_table_matches_independent_tree_with_repeats(lib, dtype):
    from benchmarks.nvfp4 import first

    torch.manual_seed(5090)
    embeddings = torch.randn(96, 4096, device="cuda", dtype=torch.float16)
    norm = torch.randn(4096, device="cuda", dtype=dtype)
    mat = Matrix(lib, torch.randn(6144, 4096, device="cuda", dtype=torch.half) * 0.02, 32, 16.0)
    table = first.build(embeddings, mat, norm)
    assert mat.scale_bits == 8
    projection = mat.streamed(parallel=True)
    if dtype == torch.float16:
        projection.compact_scales()
    ids = torch.tensor([[95, 0, 32, 31] * 8], device="cuda")
    hidden, packed = first.lookup(ids, embeddings, table)
    expected, residual = projection.norm(embeddings[ids].to(dtype), norm)
    assert torch.equal(hidden, residual)
    assert torch.equal(packed, expected.to(dtype))
    with pytest.raises(ValueError, match="whole native blocks"):
        first.build(embeddings[:-1], mat, norm)
    with pytest.raises(ValueError, match="shape"):
        first.lookup(ids[:, :31], embeddings, table)


@torch.inference_mode()
def test_masked_draft_only_refreshes_the_anchor(lib):
    from benchmarks.nvfp4 import first

    torch.manual_seed(5090)
    embed = torch.randn(64, 4096, device="cuda", dtype=torch.float16)
    masks = torch.randn(31, 4096, device="cuda", dtype=torch.bfloat16)
    norm = torch.randn(4096, device="cuda", dtype=masks.dtype)
    mat = Matrix(lib, torch.randn(6144, 4096, device="cuda", dtype=embed.dtype) * 0.02, 32, 16)
    table = first.build(embed, mat, norm)
    fixed = first.mask_rows(masks, mat, norm)
    projection = mat.streamed(parallel=True)
    for anchor in (0, 63, 17, 0):
        ids = torch.full((1, 32), 20, device="cuda", dtype=torch.long)
        ids[0, 0] = anchor
        x, z = first.lookup(ids, embed, table, fixed=fixed)
        ref = torch.cat((embed[anchor : anchor + 1].to(masks.dtype), masks))[None]
        expected, _ = projection.norm(ref, norm)
        assert x.equal(ref)
        assert z.equal(expected.to(masks.dtype))
    masks[-1, -1] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        first.mask_rows(masks, mat, norm)


@pytest.mark.parametrize("prefetch", [False, True])
@torch.inference_mode()
def test_grouped_attention_preserves_packed_bytes_and_skips_unwritten_slots(lib, prefetch):
    from benchmarks.forktree.kernels import paths
    from benchmarks.nvfp4.diagnostics.grouped import Grouped

    torch.manual_seed(5090)
    work = Path(os.environ["MINILLM_NVFP4_WORK"])
    kernel = Grouped(work, lib, prefetch=prefetch)
    with pytest.raises(ValueError, match="paired prefix"):
        kernel.tree_pack(1)

    def sample(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16)

    projection = Matrix(lib, sample(4096, 4096), 32, 8.0).streamed(parallel=True)
    projection.share_ancestors = projection.prefix_tiles = True
    q = sample(1, 32, 32, 128)
    ancestors = [[0]]
    for i in range(1, 32):
        parent = i - 1 if i % 4 in (1, 3) else i // 2
        ancestors.append([*ancestors[parent], i])
    tree = torch.tensor(
        [[0] * 32, [len(a) - 1 for a in ancestors], [sum(1 << j for j in a) for a in ancestors]],
        device="cuda",
    )
    index = paths(tree)
    for start in (0, 1, 15, 16, 63, 64, 79, 80, 81, 207, 208, 209, 255, 256, 1023, 2048, 4095, 8192):
        pos = start + torch.arange(32, device="cuda")
        key, value = sample(2, 8240, 8, 128)
        for t in (key, value):
            t[start + 32 :].fill_(float("nan"))
        cache = SimpleNamespace(keys=key, values=value)
        for path in (index, None):
            projection.lib = lib
            expected = projection.attend(q, cache, pos, tree, path, paired=True).clone()
            packed = [t.clone() for t in projection.x]
            projection.lib = kernel
            kernel.scratch.fill_(float("nan"))
            for t in projection.x:
                t.zero_()
            actual = projection.attend(q, cache, pos, tree, path, paired=True)
            assert all(torch.equal(a, b) for a, b in zip(packed, projection.x, strict=True))
            assert torch.equal(actual, expected)
            assert torch.isfinite(actual).all()

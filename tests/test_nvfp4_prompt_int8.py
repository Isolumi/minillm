"""Check numerical precision and causal masking on complete and partial tiles."""

import pytest
import torch

from benchmarks.nvfp4.diagnostics.prompt_int8 import attend
from minillm.attention import sdpa


def unpacked(rows):
    # Use FP64 division to independently check how half-integers are rounded.
    peak = rows.float().abs().amax(-1, keepdim=True)
    ratio = rows.double() * 127 / torch.where(peak > 0, peak, 1.0).double()
    return ratio.round().float() * (peak / 127.0)


def test_check_prompt_shapes_before_launch():
    q = torch.empty(1, 2, 32, 128, dtype=torch.float16)
    k = torch.empty(1, 2, 8, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="batch"):
        attend(q[0], k, k, causal=True)
    with pytest.raises(ValueError, match="causal"):
        attend(q, k, k, causal=False)


@pytest.mark.parametrize("n", [1, 2, 65, 127, 128, 129, 257, 513])
@pytest.mark.parametrize("quantize", [False, True])
@torch.inference_mode()
def test_causal_qk_against_dense_dequantization(n, quantize):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("INT8 tensor cores required")
    torch.manual_seed(5090)
    q = torch.randn((1, n, 32, 128), dtype=torch.float16, device="cuda")
    k, v = torch.randn((2, 1, n, 8, 128), dtype=q.dtype, device=q.device)
    if n == 1:
        assert torch.equal(
            attend(q, k, v, causal=False, quantize=quantize), sdpa(q, k, v, causal=False)
        )
        return
    q[:, 1].zero_()
    k[:, 0].zero_()
    if n > 2:
        # Each query contains an exact rounding tie with either sign.
        q[:, 2, :, 0] = 5.5
        q[:, 2, :, 1] = 2.75
        q[:, 2, :, 2] = -2.75
    materialize = unpacked if quantize else torch.Tensor.float
    query = materialize(q).transpose(1, 2)
    key = materialize(k).repeat_interleave(4, 2).transpose(1, 2)
    value = v.float().repeat_interleave(4, 2).transpose(1, 2)
    visible = torch.ones((n, n), dtype=torch.bool, device=q.device).tril()
    logits = query @ key.transpose(-2, -1) / 128**0.5
    probs = logits.masked_fill(~visible, -float("inf")).softmax(-1)
    expected = (probs @ value).transpose(1, 2)

    keys, values = k.clone(), v.clone()
    actual = attend(q, k, v, causal=True, quantize=quantize)
    assert torch.equal(k, keys) and torch.equal(v, values)
    error = actual.float() - expected
    assert error.abs().max() < 0.003
    assert error.norm() < 0.001 * expected.norm()
    for tensor in (q, k, v):
        tensor[:, n // 2 :].normal_()
    changed = attend(q, k, v, causal=True, quantize=quantize)
    assert torch.equal(actual[:, : n // 2], changed[:, : n // 2])


def test_resample_queries_together():
    from benchmarks.nvfp4.diagnostics.cold import paired_effect

    base = [[4, 10, 5, 1, 12], [8, 20, 10, 1, 12]]
    faster = [[2, 5, 4, 0, 0], [4, 10, 8, 1, 12]]
    effect = paired_effect(base, faster)
    assert effect["cap1_ratio_95"] == [2, 2]
    assert effect["ttft_ratio"] == 1.25
    assert effect["cap128_ratio"] == 2
    assert effect["all_change_pp"] == effect["codes_change_pp"] == -50
    assert effect["codes_change_pp_95"] == [-100, 0]
    with pytest.raises(ValueError):
        paired_effect(base, faster[:1])


def test_cold_compare_validates_metadata_and_recomputes_grades(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from benchmarks.nvfp4.diagnostics import cold

    rows = [{"index": 9, "prompt": [4] * 1020, "answers": list(range(100, 112))}]
    group = "1024-12"
    data = {group: rows}
    tok = SimpleNamespace(decode=lambda ids: " ".join(map(str, ids)))
    monkeypatch.setattr(cold, "tokenizer", lambda model: tok)
    monkeypatch.setattr(cold.span, "dataset", lambda args: data)
    policy = "mask4"
    config = dict(
        cold.POLICIES[policy],
        decode_layout="grouped_both",
        prefill_projections="fp8",
        prefill_int8_qk=False,
        prompt_peaks={},
    )

    def generate(ids, n):
        return (rows[0]["answers"] + [cold.span.rival.STOP[0]])[:n], {
            "ttft_ms": 1e-8,
            "block_lengths": [12] if n > 1 else [],
            "lookup_rounds": [False] if n > 1 else [],
        }

    trial = cold.span.measure(data, generate, policy, config, 1152)
    stats = cold.span.stats(tok, group, trial["groups"][group], rows, 1152)
    trial["summary"] = {group: dict(stats, causal_matches=13)}
    first, second = tmp_path / "one", tmp_path / "two"
    first.write_text(json.dumps(trial))
    trial["configuration"]["prefill_int8_qk"] = True
    second.write_text(json.dumps(trial))
    args = SimpleNamespace(
        out=tmp_path / "report",
        compare=[first, second],
        model=None,
        longest=1024,
        policy=policy,
        local=False,
    )
    cold.compare(args)
    report = json.loads(args.out.read_text())
    assert report["modes"]["fp8_int8"]["same_replies"] == 1
    assert report["modes"]["fp8_int8"]["correct_positions"] == 12
    extra = tmp_path / "extra"
    trial["configuration"].update(prefill_fp16_qk=True, prefill_last_only=True)
    extra.write_text(json.dumps(trial))
    args.compare.append(extra)
    args.out = tmp_path / "extended"
    with pytest.raises(ValueError, match="incompatible"):
        cold.compare(args)
    trial["configuration"].update(prefill_int8_qk=False, prefill_projections="fp8_half")
    extra.write_text(json.dumps(trial))
    cold.compare(args)
    assert "fp8_half_fp16_last" in json.loads(args.out.read_text())["modes"]
    args.compare.pop()
    trial = json.loads(second.read_bytes())
    args.out = tmp_path / "fail"
    trial["summary"][group]["correct_positions"] = 1
    second.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="measurements"):
        cold.compare(args)
    trial["configuration"]["decode_layout"] = "normal"
    second.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="incompatible"):
        cold.compare(args)


def test_half_storage_bounds_fp8_products_for_every_contraction():
    import math

    from benchmarks.nvfp4.diagnostics.storage import shift

    for size in (4096, 12288):
        for scale in (1e-6, 3e-5, 0.01, 1.0):
            gain = shift(size, scale)
            assert math.log2(gain).is_integer() and gain >= 1
            peak = size * (448**2) * scale / gain
            assert peak <= 32000
            assert gain == 1 or 2 * peak > 32000
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            shift(4096, bad)


@pytest.mark.parametrize("n", [17, 128, 241])
@torch.inference_mode()
def test_last_query_uses_all_prefix_keys_and_omits_future_mask(monkeypatch, n):
    from types import SimpleNamespace

    from benchmarks.nvfp4 import prefill

    queries = torch.zeros((1, n, 32, 128), dtype=torch.float16)
    queries[:, -1].fill_(3)
    cache = torch.zeros((2, n + 32, 8, 128), dtype=torch.float16)
    layer = SimpleNamespace(cache=SimpleNamespace(keys=cache[0], values=cache[1]), norms={})

    def qkv(x, norms, rot, pos, dst, *, row_scale):
        assert len(pos) == n
        dst.values[n - 1].fill_(4)
        return queries

    def last(q, k, v, *, causal):
        assert not causal and q.size(1) == 1 and k.size(1) == v.size(1) == n
        assert torch.all(q == 3)
        assert torch.all(v[0, -1] == 4)
        return q

    monkeypatch.setattr(prefill.K, "qkv", qkv)
    result = prefill.prompt_attention(layer, range(n), None, queries[0], None, last, last=True)
    assert result.shape == (1, 1, 4096)

    def all_rows(q, k, v, *, causal):
        assert causal and q.size(1) == k.size(1) == v.size(1) == n
        return q

    result = prefill.prompt_attention(layer, range(n), None, queries[0], None, all_rows)
    assert result.shape == (1, n, 4096)


@torch.inference_mode()
def test_half_fp8_output_is_finite_and_tracks_float_storage():
    from types import SimpleNamespace

    from benchmarks.nvfp4.diagnostics.storage import Half

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("FP8 required")
    k = 12288
    weight = torch.full((256, k), 448.0, device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
    x = weight[:32].clone()
    layer = SimpleNamespace(weight=weight, scale=torch.tensor(0.001, device="cuda"))
    p = SimpleNamespace(products=SimpleNamespace(one=torch.ones(1, device="cuda")))
    pack = Half(p, layer)
    s = torch.linspace(1e-6, 0.001, 32, device="cuda")[:, None].contiguous()
    values, scale = pack(x, s)
    assert torch.isfinite(values).all() and values.dtype == torch.float16
    expected = torch._scaled_mm(
        x, weight.t(), p.products.one, layer.scale, out_dtype=torch.float32, use_fast_accum=True
    )
    torch.testing.assert_close(values.float() * scale, expected * s, rtol=0.001, atol=0.00001)

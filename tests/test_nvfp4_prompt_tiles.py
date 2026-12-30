"""Coverage, fallback and graph reuse for short prompts."""

from copy import copy
from types import SimpleNamespace

import pytest
import torch

from benchmarks.nvfp4 import prompt_tiles as pt


def test_multi_policy_captures_only_share_identical_serial_prefills(monkeypatch):
    from benchmarks.nvfp4 import benchmark as bm

    monkeypatch.setattr(bm, "PromptGraphs", lambda *_: object())
    graphs = bm.comparison_graphs
    p = SimpleNamespace(
        shared_prompts={},
        prompt_stream=None,
        prompt_plans=object(),
        prompt_last=192,
        prompt_gate=32,
        mask=123,
        reduced_first=True,
        deferred=True,
        use_buckets=True,
        basis=(None, None, "head"),
        pos=torch.zeros(2),
        lengths=torch.zeros(2),
        buf=torch.zeros(2),
        cache=torch.zeros(2),
    )
    first = graphs(p, 16, 192)
    q = copy(p)
    q.spine = object()  # A different draft scorer does not change prompt work.
    assert graphs(q, 16, 192) is first
    assert graphs(q, 17, 192) is not first
    assert graphs(q, 16, 191) is not first
    for field, value in vars(p).items():
        if field in {"shared_prompts", "prompt_stream"}:
            continue
        r = copy(p)
        replacement = value.clone() if isinstance(value, torch.Tensor) else None
        setattr(r, field, replacement)
        assert graphs(r, 16, 192) is not first, field
    q.prompt_stream = object()
    assert graphs(q, 16, 192) is not graphs(q, 16, 192)
    del p.shared_prompts
    assert graphs(p, 16, 192) is not graphs(p, 16, 192)


def test_prompt_tiles_leave_the_verifier_alone():
    from benchmarks.nvfp4.benchmark import POLICIES

    assert POLICIES["prompt_tiles4"] == dict(POLICIES["retimed4"], prompt_tiles=True)


def test_dispatch_only_measured_intervals_and_matrix_shapes():
    # No rounded-up prompt lengths. Each interval has direct product and KV checks.
    for m in range(1, 1152):
        early = 49 <= m <= 64
        middle = 82 <= m <= 96
        late = 145 <= m <= 160
        assert pt.columns(m, 4096, 12288) == (
            64 if early else 128 if middle or late else None
        )
        assert pt.columns(m, 6144, 4096) == (128 if early or middle else None)
        assert pt.columns(m, 4096, 4096) == (128 if middle or late else None)
        assert pt.columns(m, 24576, 4096) is None
        assert pt.columns(m, 4096, 6144) is None


def test_probe_failure_falls_back_to_original_cublas_plan(monkeypatch):
    plans = pt.Tiles.__new__(pt.Tiles)
    plans.original = SimpleNamespace(project=lambda x, w: "original")
    plans.selected = {(63, 4096, 12288): 64}
    monkeypatch.setattr(pt, "project", lambda x, layer, width: width)
    layer = SimpleNamespace(weight=SimpleNamespace(shape=(4096, 12288)))
    assert plans.project(range(63), layer) == 64
    assert plans.project(range(64), layer) == "original"
    layer.weight.shape = (4096, 4096)
    assert plans.project(range(63), layer) == "original"


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(49, 4096, 12288), (63, 6144, 4096), (92, 4096, 4096), (151, 4096, 12288)],
)
@torch.inference_mode()
def test_projection_matches_reference_or_is_rejected(m, n, k, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120")
    rng = torch.Generator(device="cuda").manual_seed(5090)
    one = torch.ones((), device="cuda")
    layer = SimpleNamespace(
        weight=torch.randn((n, k), device="cuda", generator=rng).to(
            torch.float8_e4m3fn
        ),
        scale=one * 0.0013,
    )
    plans = pt.Tiles.__new__(pt.Tiles)
    plans.original = SimpleNamespace(products=SimpleNamespace(one=one))
    width = pt.columns(m, n, k)
    blocks = [layer] * 3
    actual = pt.project

    # Reproduce the same probes independently. Algorithm choice can vary by
    # CUDA release, so agreement with the runtime decides admission per shape.
    replay = torch.Generator(device="cuda").manual_seed(5090)
    all_equal = True
    for gain in (50, 10, 95):
        x = torch.randn((m, k), device="cuda", generator=replay)
        x = x.mul_(gain).clamp_(-448, 448).to(torch.float8_e4m3fn)
        expected = torch._scaled_mm(
            x,
            layer.weight.t(),
            one,
            layer.scale,
            out_dtype=torch.float32,
            use_fast_accum=True,
        )
        y = actual(x, layer, width)
        assert y.dtype == torch.float32 and y.shape == expected.shape
        assert torch.isfinite(y).all()
        all_equal &= torch.equal(expected, y)
    assert plans.matches(blocks, m, width, replay.manual_seed(5090)) == all_equal
    monkeypatch.setattr(
        pt, "project", lambda *args: torch.full_like(expected, float("nan"))
    )
    assert not plans.matches(blocks, m, width, replay)

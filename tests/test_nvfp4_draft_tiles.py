"""Check packed DSpine causal attention on the same path used for live proposals."""

import os
from pathlib import Path

import pytest
import torch

from benchmarks.forktree.engine import CONTEXT, SPAN, Cache
from benchmarks.nvfp4.attention import draft
from benchmarks.nvfp4.benchmark import POLICIES
from benchmarks.nvfp4.matrix import Matrix, library


def test_draft_tiles_only_replace_proposal_attention():
    assert POLICIES["draft_tiles4"] == dict(POLICIES["paired4"], pack_draft_attention=True)
    with pytest.raises(ValueError, match="staged"):
        Matrix.__new__(Matrix).draft_attention(None, None, None)
    with pytest.raises(ValueError, match="staged"):
        Matrix.__new__(Matrix).draft_rotate(None, None, None, None, None)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@torch.inference_mode()
def test_draft_rotation_keeps_bf16_rounding_for_both_qkv_sources(dtype):
    from benchmarks.forktree.kernels import qkv
    from minillm.attention import angles

    root = os.environ.get("MINILLM_NVFP4_WORK")
    if not root or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    torch.manual_seed(5090)
    lib = library(Path(root))

    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    weight = sample(4096, 4096).half() / 64
    m = Matrix(lib, weight, 32, 8.0).streamed(parallel=True)
    m.stage_draft()
    norms = {name + "_norm.weight": sample(128) for name in ("q", "k")}
    for n in (0, 15, 127, CONTEXT):
        pos = torch.arange(n, n + 32, device="cuda")
        rot = angles(pos, torch.bfloat16)
        raw = torch.randn((1, 32, 6144), device="cuda", dtype=dtype)
        kv = sample(2, SPAN, 8, 128)
        expected = kv.clone()
        gold = qkv(raw.bfloat16(), norms, rot, pos, Cache(*expected))
        actual = m.draft_rotate(raw, norms, rot, pos, Cache(*kv))
        assert torch.equal(gold, actual)
        assert torch.equal(kv, expected)


@torch.inference_mode()
def test_causal_draft_tiles_on_replayed_prefixes():
    root = os.environ.get("MINILLM_NVFP4_WORK")
    if not root or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    torch.manual_seed(5090)
    lib = library(Path(root))

    def bf(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        m = Matrix(lib, bf(4096, 4096).half() / 64, 32, 8.0).streamed(parallel=True)
        m.stage_draft()
        q = bf(1, 32, 32, 128)
        kv = bf(2, SPAN, 8, 128)
        cache = Cache(*kv)
        rows = torch.arange(32, device="cuda")
        pos = rows.clone()
        m.draft_attention(q, cache, pos)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = m.draft_attention(q, cache, pos)

        for n in (0, 1, 15, 16, 31, 64, 97, 127, 129, 254, 512, CONTEXT):
            pos.copy_(rows + n)
            kv.fill_(float("nan"))
            cache.values[: n + 32].normal_()
            cache.keys[: n + 32].zero_()
            q.zero_()
            # Each query can select exactly its own position. Check GQA
            # ordering and every packed byte, including the scales.
            q[0, rows, :, rows] = 64
            cache.keys[pos, :, rows] = 64
            ref = cache.values[n : n + 32].repeat_interleave(4, 1).reshape(32, 4096)
            expected = m.project(ref)
            gold = [t.clone() for t in (expected, *m.x)]
            for t in (y, *m.x):
                t.view(torch.uint8).fill_(0xD5)
            graph.replay()
            for a, b in zip(gold, (y, *m.x), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

            # The tiled reduction groups scores differently from Triton.
            # Compare the projected result and check the causal boundary exactly.
            q.normal_()
            cache.keys[: n + 32].normal_()
            ref = draft(q, cache, pos, causal=True)
            expected = m.project(ref.view(32, 4096)).float()
            graph.replay()
            before = y.clone()
            assert (before.float() - expected).norm() / expected.norm() < 0.07
            for cutoff in (1, 5, 16, 31):
                kv[:, n + cutoff : n + 32].neg_()
                graph.replay()
                assert torch.equal(y[:, :cutoff], before[:, :cutoff])
                assert not torch.equal(y[:, cutoff:], before[:, cutoff:])
                kv[:, n + cutoff : n + 32].neg_()
    stream.synchronize()

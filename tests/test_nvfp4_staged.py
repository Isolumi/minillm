"""Dependency checks for the staged Qwen and DSpine kernels on SM120."""

import copy
import os
from pathlib import Path

import pytest
import torch

from benchmarks.nvfp4.matrix import Matrix, library


def test_staged_policy_only_changes_the_verifier_schedule():
    from benchmarks.nvfp4.benchmark import POLICIES

    assert POLICIES["staged4"] == dict(POLICIES["pool4"], overlap_verifier=True)
    assert POLICIES["staged_draft4"] == dict(POLICIES["staged4"], overlap_draft=True)


def test_retimed_policy_preserves_tree_and_rejects_unsupported_schedules():
    from benchmarks.nvfp4.benchmark import POLICIES

    assert POLICIES["retimed4"] == dict(
        POLICIES["concurrent4"], retime_qkv=True, overlap_prompt=True
    )
    m = Matrix.__new__(Matrix)
    m.n = 6144
    with pytest.raises(ValueError, match="staged QKV"):
        m.retime_qkv()
    m.staged = True
    # Noncompact QKV keeps the standard schedule.
    m._multiply = True
    m.retime_qkv()
    assert m._multiply is True
    m.n = 4096
    with pytest.raises(ValueError, match="staged QKV"):
        m.retime_qkv()


def test_reject_unsupported_staged_projection_before_launch():
    m = Matrix.__new__(Matrix)
    m.rows, m.n, m.k = 15, 4096, 12288
    with pytest.raises(ValueError, match="32-row"):
        m.stage_verifier()
    with pytest.raises(ValueError, match="32-row"):
        m.stage_draft()
    m.rows, m.n, m.k, m.adaptive = 32, 24576, 4096, True
    with pytest.raises(ValueError, match="draft activation"):
        m.stage_draft()
    m.rows, m.n, m.k = 32, 151936, 4096
    with pytest.raises(ValueError, match="32-row"):
        m.stage_verifier()
    m.n, m.k, m.scale_bits = 4096, 12288, 6
    with pytest.raises(ValueError, match="striped"):
        m.stage_verifier()


@pytest.fixture(scope="module")
def lib():
    root = os.environ.get("MINILLM_NVFP4_WORK")
    if not root or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    return library(Path(root))


@pytest.mark.parametrize("compact,retime", [(False, False), (True, False), (True, True)])
@torch.inference_mode()
def test_staged_layer_replaces_poisoned_inputs_on_replay(lib, compact, retime):
    """Test a complete producer chain, including the next layer's normalization."""
    from benchmarks.forktree.engine import SPAN, Cache
    from benchmarks.forktree.kernels import paths
    from minillm.attention import angles

    torch.manual_seed(5090)

    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float16)

    def matrix(n, k):
        view = Matrix(lib, sample(n, k) * 0.015625, 32, 8.0).streamed(parallel=n != 24576)
        view.adaptive = n == 24576 or k == 12288
        if compact:
            # All scale bytes are eligible. Exercise the striped down layout too.
            view.w[1].random_(87, 122)
            view.compact_scales()
            if k == 12288:
                view.stripe_down()
        return view

    qkv, out, gate, _down = serial = (
        matrix(6144, 4096),
        matrix(4096, 4096),
        matrix(24576, 4096),
        matrix(4096, 12288),
    )
    qkv.prefetch_qkv = gate.prefetch_gate = True
    qkv.output_bits = out.w[0]
    out.prefix_tiles = out.share_ancestors = True
    staged = tuple(copy.copy(m) for m in serial)
    for m in staged:
        m.stage_verifier()
    if retime:
        staged[0].retime_qkv()
    assert all(not m.staged for m in serial)

    # Two branches sharing a root, with physical slots interleaved across branches.
    ancestors = [[0]]
    for i in range(1, 32):
        ancestors.append(ancestors[max(0, i - 2)] + [i])
    tree = torch.tensor(
        [[0] * 32, [len(a) - 1 for a in ancestors], [sum(1 << j for j in a) for a in ancestors]],
        device="cuda",
    )
    path = paths(tree)
    before, after = sample(4096), sample(4096)
    norms = {k + "_norm.weight": sample(128) for k in ("q", "k")}
    src, residual = sample(2, 1, 32, 4096)
    prefix = sample(2, SPAN, 8, 128)
    cache = Cache(*prefix)
    slots = torch.arange(32, device="cuda")
    rot = angles(tree[1], torch.float16)

    def forward(matrices):
        qkv, out, gate, down = matrices
        z, x = qkv.norm(src, before, residual)
        q = qkv.rotate(z, norms, rot, slots, cache)
        h = out.attend(q, cache, slots, tree, path, paired=True)
        delta, x = gate.mlp(x, after, h, down)
        final, total = qkv.norm(x, before, delta)
        return z, q, h, delta, x, final, total

    scratch = tuple(t for m in serial for t in m.x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(staged)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = forward(staged)

        # Change the inputs, including the prefix length, between replays. The
        # stale value can select the same token, so compare every output byte.
        for n in (0, 41, 64, 125, SPAN - 32):
            slots.copy_(n + torch.arange(32, device="cuda"))
            for dst, val in zip(rot, angles(n + tree[1], torch.float16), strict=True):
                dst.copy_(val)
            src.normal_()
            residual.normal_()
            prefix.normal_()
            bound = prefix[:, n : n + 32]
            gold = [t.clone() for t in (*forward(serial), *scratch, bound)]
            assert all(torch.isfinite(t).all() for t in gold)
            for poison in (0, 0xD5, 0xBA):
                for t in (*outputs, *scratch, bound):
                    t.view(torch.uint8).fill_(poison)
                graph.replay()
                for a, b in zip(gold, (*outputs, *scratch, bound), strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    stream.synchronize()


@pytest.mark.parametrize("compact,retime", [(False, False), (True, False), (True, True)])
@torch.inference_mode()
def test_draft_reads_the_current_bf16_bridge_on_every_replay(lib, compact, retime):
    torch.manual_seed(5090)

    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    def matrix(n, k):
        w = torch.randn((n, k), device="cuda", dtype=torch.float16) * 0.015625
        m = Matrix(lib, w, 32, 8.0).streamed(parallel=n != 24576)
        if compact and (n == 24576 or k == 12288):
            m.w[1].random_(87, 122)
            m.compact_scales()
            if k == 12288:
                m.stripe_down()
        return m

    serial = (matrix(6144, 4096), matrix(4096, 4096), matrix(24576, 4096), matrix(4096, 12288))
    serial[2].prefetch_gate = True
    if retime:
        serial[0].w[1].random_(87, 122)
    staged = tuple(copy.copy(m) for m in serial)
    if retime:
        staged[0].compact_scales()
        assert staged[0].scale_bits == 6
    for m in staged:
        m.stage_draft()
    if retime:
        staged[0].retime_qkv()
    assert all(not m.staged for m in serial)

    before, after = sample(4096), sample(4096)
    src, update = sample(2, 1, 32, 4096)
    partial = sample(32, 4096)

    def forward(matrices):
        qkv, out, gate, down = matrices
        # The bridge writes BF16. The QKV normalization has no separate residual.
        x = src + update
        z, _ = qkv.norm(x, before)
        attn = out.project(partial)
        delta, residual = gate.mlp(x, after, attn, down)
        return x, z, attn, delta, residual

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scratch = tuple(t for m in serial for t in m.x)
    with torch.cuda.stream(stream):
        forward(staged)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = forward(staged)
        for _ in range(5):
            src.normal_()
            update.normal_()
            partial.normal_()
            gold = [t.clone() for t in (*forward(serial), *scratch)]
            assert all(torch.isfinite(t).all() for t in gold)
            for poison in (0, 0xD5, 0xBA):
                for t in (*outputs, *scratch):
                    t.view(torch.uint8).fill_(poison)
                graph.replay()
                for a, b in zip(gold, (*outputs, *scratch), strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    stream.synchronize()

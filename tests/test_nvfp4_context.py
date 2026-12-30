import copy
import os
from pathlib import Path

import pytest
import torch

from benchmarks.nvfp4.benchmark import POLICIES
from benchmarks.nvfp4.engine import Engine
from benchmarks.nvfp4.matrix import Matrix, library
from benchmarks.nvfp4.profile import group_context
from minillm.attention import angles


def test_concurrent_only_changes_context():
    assert POLICIES["concurrent4"] == dict(POLICIES["draft_tiles4"], overlap_context=True)


@pytest.mark.parametrize(
    "table", ("indexSelectLargeIndex", "void at::native::vectorized_gather_kernel<16, long>")
)
def test_context_profile_does_not_double_count_interleaved_kernels(table):
    head = ["void verifier::attend<4>", "matmul", "_dot_candidates", "_winner"]
    side = [table] * 2 + [
        "void draft::gather",
        "void draft::features<4096>",
        "_norm",
        "void draft::pack_state",
        "void draft::features<10240>",
        "_write_pair",
    ]
    names = head[:1] + side[:3] + head[1:2] + side[3:] + head[2:] + ["accept"]
    kernels = list(zip(names, range(len(names)), strict=True))
    grouped = group_context(kernels)
    assert [k for k, _ in grouped] == head + side + ["accept"]
    assert sorted(kernels) == sorted(grouped)
    with pytest.raises(ValueError, match="context"):
        group_context(kernels[:1] + kernels[2:])


@torch.inference_mode()
def test_context_stream_joins_before_copying_accepted_rows():
    root = os.environ.get("MINILLM_NVFP4_WORK")
    if not root or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    torch.manual_seed(5090)
    lib = library(Path(root))
    bf, fp = torch.bfloat16, torch.float16

    def sample(*shape, dtype=fp):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    def matrix(n, k):
        return Matrix(lib, sample(n, k) / 128, 32, 12).streamed()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        base = Engine.__new__(Engine)
        base.draft4 = True
        base.feature4 = matrix(4096, 20480)
        base.context4 = matrix(10240, 4096)
        base.dlayers = range(5)
        base.hidden_norm = sample(4096, dtype=bf)
        base.knorm = sample(5, 128, dtype=bf)
        base.norm = sample(4096)
        base.normalize = torch.mul
        base._verify_scores = lambda x: x.argmax(-1)
        base.cache = torch.zeros((10, 256, 1024), device="cuda", dtype=torch.int16)
        base.rot = {bf: angles(torch.arange(256, device="cuda"), bf)}
        base.pos = torch.arange(32, device="cuda")
        positions = base.pos.clone()
        taps = [sample(1, 32, 4096) for _ in range(5)]
        last = sample(1, 32, 4096)
        dst = torch.empty_like(base.cache)
        p = copy.copy(base)
        p.context_stream = torch.cuda.Stream()
        p.cache = torch.empty_like(base.cache)
        indices = torch.arange(32, device="cuda")

        def step():
            p._score_and_cache(last, taps, positions)
            # A later synchronize could mask a missing stream join. Read
            # the cache immediately on the same stream as commit.
            dst.copy_(p.cache)

        base._score_and_cache(last, taps, positions)
        step()
        assert torch.equal(p.choices, base.choices)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
        for offset in (0, 95, 224, 17):
            base.pos.copy_(indices + offset)
            positions.copy_(indices // 2 + offset)
            for t in [last, *taps]:
                t.normal_()
            base.cache.fill_(-776)
            base._score_and_cache(last, taps, positions)
            expected = [t.clone() for m in (base.feature4, base.context4) for t in m.x]
            for m in (p.feature4, p.context4):
                for t in m.x:
                    t.view(torch.uint8).fill_(213)
            p.cache.fill_(-776)
            graph.replay()
            assert torch.equal(dst, base.cache)
            assert torch.equal(p.choices, base.choices)
            observed = [t for m in (p.feature4, p.context4) for t in m.x]
            assert all(torch.equal(x, y) for x, y in zip(expected, observed, strict=True))

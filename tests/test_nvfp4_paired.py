"""The row schedule may change. Every row must still see its own logical prefix."""

import os
import random
from pathlib import Path

import pytest
import torch

from benchmarks.forktree.engine import CONTEXT, SPAN, Cache
from benchmarks.forktree.kernels import paths
from benchmarks.nvfp4.benchmark import POLICIES
from benchmarks.nvfp4.engine import Engine
from benchmarks.nvfp4.matrix import Matrix, library


def test_matched_policy_keeps_draft_and_verifier_arithmetic():
    assert POLICIES["paired4"] == dict(POLICIES["sender4"], match_rows=True)
    p = Engine.__new__(Engine)
    p.ordered, p.match_rows = False, True
    assert p._paths() is None
    with pytest.raises(ValueError, match="staged"):
        Matrix.__new__(Matrix).match_paths(None, None)


def schedule(links):
    remaining = set(range(32))
    pairs, singles = [], []
    while remaining:
        child = max(remaining)
        remaining.remove(child)
        available = remaining.intersection(links[child])
        if available:
            parent = max(available)
            pairs.append((parent, child, True))
            remaining.remove(parent)
        else:
            singles.append(child)
    singles.reverse()
    return pairs + [(a, b, False) for a, b in zip(singles[::2], singles[1::2], strict=True)]


def check(plan, links, n):
    rows = plan[0].view(16, 4).tolist()
    for (a, b, shared), row in zip(schedule(links), rows, strict=True):
        flags = len(links[a]) | (len(links[b]) << 8) | (int(shared) << 16)
        assert row == [a, b, n, flags]
    for path, row in zip(links, plan[1:].tolist(), strict=True):
        actual = [*range(n - n % 16, n), *(n + i for i in path)]
        assert row == actual + [0] * (len(row) - len(actual))


@torch.inference_mode()
def test_matched_paths_and_packed_attention_follow_live_tree_on_replay():
    folder = os.environ.get("MINILLM_NVFP4_WORK")
    if not folder or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    lib = library(Path(folder))
    rng = random.Random(5090)
    torch.manual_seed(5090)

    def half(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float16)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        m = Matrix(lib, half(4096, 4096) * 0.015625, 32, 8.0).streamed(parallel=True)
        m.share_ancestors = m.prefix_tiles = True
        m.stage_verifier()
        pos = torch.arange(32, device="cuda")
        tree = torch.zeros((3, 32), device="cuda", dtype=torch.long)
        tree[2].fill_(1)
        q = half(1, 32, 32, 128)
        kv = half(2, SPAN, 8, 128)
        cache = Cache(*kv)

        def run():
            plan = m.match_paths(tree, pos)
            y = m.attend(q, cache, pos, tree, plan, paired=True)
            return plan, y

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            plan, result = run()
        for n in (0, 1, 15, 16, 31, 62, 64, 81, 125, 193, 512, CONTEXT):
            pos.copy_(n + torch.arange(32, device="cuda"))
            q.normal_()
            kv.normal_()
            kv[:, n + 32 :].fill_(float("nan"))
            for stride in (1, 2, 32, None):
                links = [[0]]
                for i in range(1, 32):
                    parent = max(0, i - stride) if stride else rng.randrange(i)
                    links.append(links[parent] + [i])
                tree[1:].copy_(
                    torch.tensor(
                        [[len(b) - 1 for b in links], [sum(1 << i for i in b) for b in links]],
                        device="cuda",
                    )
                )
                expected = m.attend(q, cache, pos, tree, paths(tree), paired=True)
                gold = [t.clone() for t in (expected, *m.x)]
                assert torch.isfinite(gold[0]).all()
                for t in (plan, result, *m.x):
                    t.view(torch.uint8).fill_(0xD5)
                graph.replay()
                check(plan, links, n)
                for a, b in zip(gold, (result, *m.x), strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    stream.synchronize()

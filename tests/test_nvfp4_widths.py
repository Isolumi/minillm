import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.nvfp4.diagnostics import paths, prices, trees, widths


def test_layout():
    for m in (16, 32, 48, 64):
        rows = widths.layout(m)
        assert len(rows) == m and rows == widths.layout(64)[:m]
        for i, row in enumerate(rows):
            assert row[-1] == i and 1 <= len(row) <= 16
            assert all(rows[ancestor] == row[: idx + 1] for idx, ancestor in enumerate(row))


def test_static_prices():
    samples = {k: {"median_ms": {"16": 2, "32": 3, "48": 3.5, "64": 5}} for k in (32, 128)}
    row = {"ttft_ms": 1.0, "total_ms": 13.0, "output_ids": [42] * 4, "block_lengths": [1, 1, 1]}
    trace = [([36], 0), ([], 0), ([], 0)]
    model = prices.model(samples, [(trace, None)], [row], [100])
    assert model["32"]["estimated_tokens_s"] == pytest.approx(4000 / 13)
    assert model["48"]["passes"] == 2
    assert model["48"]["estimated_tokens_s"] == pytest.approx(4000 / 10)
    assert model["16"]["estimated_tokens_s"] == pytest.approx(4000 / 10)
    assert model["oracle"]["estimated_tokens_s"] == pytest.approx(4000 / 8.5)
    assert model["oracle"]["width_counts"] == {16: 1, 48: 1}


def test_copy():
    samples = {k: {"median_ms": {"16": 2, "32": 3, "48": 3.5, "64": 5}} for k in (32, 128)}
    row = {"ttft_ms": 1.0, "total_ms": 5.0, "output_ids": [42] * 3, "block_lengths": [2]}
    trace = [([], 2), ([], 0)]
    result = prices.model(samples, [(trace, None)], [row], [200])
    for entry in result.values():
        assert entry["estimated_tokens_s"] == pytest.approx(600)
        assert entry["width_counts"] == {32: 1}


@pytest.fixture(scope="module")
def work():
    folder = os.environ.get("MINILLM_NVFP4_WORK")
    if not folder or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    return Path(folder)


@pytest.mark.parametrize("n", [16, 32, 48, 64])
def test_full_width_path_and_cache_commit(n, work):
    # Follow a chain through the far end of the row allocation, including
    # rows above 31. A stop at the leaf must be returned without a KV entry.
    cfg = SimpleNamespace(products=SimpleNamespace(lib=None), mapping=None)
    zero = torch.zeros(1024, 4, dtype=torch.bfloat16, device="cuda")
    plan = trees.Tree(cfg, (zero, zero), work, n)
    tree = torch.zeros(3, n, dtype=torch.long, device="cuda")
    tree[0] = torch.arange(n, device="cuda") + 200
    plan.parents.fill_(-1)
    slots = [0, n // 2, n - 1]
    answers = torch.zeros(n, dtype=torch.long, device="cuda")
    for i, s in enumerate(slots):
        tree[1, s] = i
        if i:
            plan.parents[s] = slots[i - 1]
            answers[slots[i - 1]] = tree[0, s]
    answers[slots[-1]] = 151645
    assert plan.path(tree)[-1, :3].tolist() == slots
    start = 11
    span = start + n
    cache = (
        torch.arange(span, device="cuda", dtype=torch.int16)[None, :, None]
        .expand(82, -1, 1024)
        .contiguous()
    )
    lengths = torch.tensor([0, start + n], device="cuda", dtype=torch.int32)
    pos = torch.arange(start, span, device="cuda")
    buf = torch.zeros(1, 15, device="cuda", dtype=torch.long)
    plan.reset([0] * start, 200, 32)
    plan.commit(tree, answers, pos, lengths, buf, cache, (151643, 151645))
    assert plan.result[:4].tolist() == [3, 200 + n // 2, 200 + n - 1, 151645]
    assert buf[0, 0].item() == 151645
    assert pos.tolist() == list(range(start + 3, span + 3))
    assert lengths.tolist() == [0, start + n + 3]
    assert cache[:, :start, :].equal(
        torch.arange(start, device="cuda")[None, :, None].expand(82, -1, 1024)
    )
    for j, src in enumerate(slots):
        assert (cache[:, start + j] == start + src).all()


@pytest.mark.parametrize("n", [16, 32])
def test_chain_tracks_parent_indices_across_depths(n, work):
    m = 512
    root = torch.tensor([321], device="cuda")
    ids = torch.arange(m * 15, device="cuda").reshape(15, m)
    values = torch.zeros_like(ids, dtype=torch.bfloat16)
    bias = torch.zeros(15, m, m, dtype=torch.bfloat16, device="cuda")
    prev = 0
    target = [321]
    for d in range(15):
        nxt = ((d + 1) * 373) % m
        bias[d, prev, nxt] = 1
        target.append(d * m + nxt)
        prev = nxt
    tree = torch.empty((3, n), dtype=torch.long, device="cuda")
    parents = torch.empty(n, dtype=torch.int32, device="cuda")
    paths._chain[(1,)](root, ids, values, bias, tree, parents, m, n, num_warps=1)
    assert tree[0, :16].tolist() == target
    assert tree[1, :16].tolist() == list(range(16))
    assert parents.tolist() == [*range(-1, 15), *([-1] * (n - 16))]

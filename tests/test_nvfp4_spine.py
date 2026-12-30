import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.nvfp4 import attention, spine
from benchmarks.nvfp4.coverage import Coverage, ranks


def test_gate_query_and_previous_token_both_control_edge_score():
    # The two forecast steps have different gate inputs. The true previous
    # token at the second position has a negative outgoing value.
    seq = torch.tensor([0, 2, 1])
    ids = torch.tensor([[[1, 2], [1, 2]]])
    base = torch.tensor([[[1, 0], [0, 1]]], dtype=torch.bfloat16)
    send = torch.tensor([[0, 4], [0, 0], [0, -4]], dtype=torch.bfloat16)
    gains = torch.tensor([[0], [0], [1]], dtype=torch.bfloat16)
    queries = torch.tensor([[[2.0], [-10.0]]])
    assert ranks(seq, ids, base, (send, gains), queries=queries) == ([[2, 2]], [[1, 2]])
    queries[0, 1] = 2.0
    assert ranks(seq, ids, base, (send, gains), queries=queries) == ([[2, 2]], [[1, 1]])


def test_full_depth_still_requires_the_bonus_decision():
    trace = [(list(range(1, min(32, 33 - i))), 0) for i in range(33)]
    perfect = [[1] * 31] * len(trace)
    observation = Coverage()
    observation.add(trace, {"block_lengths": [32, 1]}, perfect, perfect, 128, depth=31)
    assert observation.passes["perfect_31"] == 2
    assert observation.passes["conditioned_chain"] == 2
    assert not observation.misses


@pytest.fixture(scope="module")
def work():
    folder = os.environ.get("MINILLM_NVFP4_WORK")
    if not folder or not torch.cuda.is_available():
        pytest.skip("Set MINILLM_NVFP4_WORK to the SM120 build directory")
    return Path(folder)


def test_bridge_normalization_uses_float32_and_handles_empty_rows(work):
    torch.manual_seed(5090)
    x = torch.randn((32, 4096), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    out = torch.empty_like(x)
    scale = torch.empty((32,), device=x.device, dtype=torch.float32)
    kernel = spine._unit[(32,)](x, out, scale, num_warps=8)
    assert "f64" not in kernel.asm["ttir"]
    expected = x.float().square().mean(-1).clamp_min(1.2e-38).sqrt()
    torch.testing.assert_close(scale, expected, atol=0, rtol=1e-6)
    torch.testing.assert_close(
        out.float(), x.float() / (expected[:, None] + 1e-6), atol=0, rtol=0.005
    )


@pytest.mark.parametrize("start", (1, 119, 511))
def test_draft_sees_prefix_and_only_earlier_rows_including_itself(work, start):
    torch.manual_seed(5090)
    q = torch.randn(1, 32, 32, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 1184, 8, 128, device="cuda", dtype=torch.bfloat16)
    n = start + 32
    k[n:] = v[n:] = float("nan")
    positions = torch.arange(32, device="cuda") + start
    cache = SimpleNamespace(keys=k, values=v)
    got = attention.draft(q, cache, positions, causal=True)
    keys, values = [t[:n].repeat_interleave(4, dim=1).transpose(0, 1).float() for t in (k, v)]
    logits = q.float().transpose(1, 2) @ keys.transpose(1, 2) / 128**0.5
    future = torch.arange(n, device="cuda") > positions[:, None]
    ref = (logits.masked_fill(future, -torch.inf).softmax(-1) @ values).transpose(1, 2)
    assert (got.float() - ref).norm() / ref.norm() < 0.005
    # Mutate the odd row of a two-query tile. The adjacent row cannot see it.
    v[start + 15 :] = -3
    again = attention.draft(q, cache, positions, causal=True)
    assert torch.equal(got[:, :15], again[:, :15])
    assert not torch.equal(got[:, 15:], again[:, 15:])


def test_causal_tree_can_fill_31_future_slots(work):
    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    search = spine.Tree(p, work)
    ids = torch.arange(31 * 128, device="cuda").reshape(31, 128)
    values = torch.zeros_like(ids, dtype=torch.bfloat16)
    bias = torch.zeros(31, 128, 128, device="cuda", dtype=torch.bfloat16)
    previous = 0
    chain = [321]
    for i in range(31):
        following = (i + 1) * 47 % 128
        bias[i, previous, following] = 60
        previous = following
        chain.append(i * 128 + following)
    query = torch.empty(31, 512, device="cuda")
    root = torch.tensor([chain[0]], device="cuda")
    tree = torch.empty(3, 32, device="cuda", dtype=torch.long)
    search.plan(root, ids, values, bias, tree, query=query)
    assert tree[0].tolist() == chain
    assert tree[1].tolist() == list(range(32))
    assert search.parents.tolist() == list(range(-1, 31))
    with pytest.raises(ValueError):
        search.plan(root, ids[:15], values, bias, tree, query=query)


@pytest.mark.parametrize("width", [16, 32, 48, 64])
def test_wider_spine_tree_preserves_all_covered_ancestors(work, width):
    from benchmarks.nvfp4.diagnostics.trees import SpineTree

    p = SimpleNamespace(products=SimpleNamespace(lib=None))
    search = SpineTree(p, work, width)
    ids = torch.arange(31 * 128, device="cuda").reshape(31, 128)
    values = torch.zeros_like(ids, dtype=torch.bfloat16)
    bias = torch.zeros(31, 128, 128, device="cuda", dtype=torch.bfloat16)
    bias[:, :, 7] = 80
    tree = torch.empty(3, width, device="cuda", dtype=torch.long)
    query = torch.zeros(31, 512, device="cuda")
    root = torch.tensor([451], device="cuda")
    search.plan(root, ids, values, bias, tree, query=query)
    n = min(width, 32)
    assert tree[0, :n].tolist() == [451] + [7 + i * 128 for i in range(n - 1)]
    assert tree[1].max().item() == n - 1
    assert search.path(tree)[n - 1, :n].tolist() == list(range(n))
    with pytest.raises(ValueError, match="Mismatched"):
        search.plan(root, ids, values, bias[:, :, :64], tree, query=query)

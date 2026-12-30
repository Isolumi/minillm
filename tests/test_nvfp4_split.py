"""Compare a forked split-attention query with the same logical chain in several layouts."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks.nvfp4.diagnostics.grouped import Grouped
from benchmarks.nvfp4.diagnostics.split import Projection, Scratch


def test_split_attention_preserves_verifier_output_schedule():
    calls = []
    inner = SimpleNamespace(stage_verifier=lambda: calls.append("staged"))
    wrapped = Projection(SimpleNamespace(streamed=lambda *, parallel: inner), object())
    wrapped.streamed(parallel=True).stage_verifier()
    assert calls == ["staged"]


def test_grouped_attention_handles_both_paired_entry_points():
    grouped = object.__new__(Grouped)
    grouped.standard = SimpleNamespace(staged_attention=lambda *args: pytest.fail("used default"))
    grouped.scratch = SimpleNamespace(data_ptr=lambda: 314)
    grouped.pack = lambda *args: args
    inputs = tuple(range(10))
    assert grouped.tree_pack(*inputs, 3) == (*inputs, 314)
    assert grouped.staged_attention(*inputs, 12345) == (*inputs, 314)
    with pytest.raises(ValueError, match="paired"):
        grouped.tree_pack(*inputs, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_splitting_does_not_leak_siblings_or_depend_on_where_a_pass_starts():
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(5090)
    query = torch.randn((32, 128), device=device, dtype=torch.half, generator=rng)
    table = torch.randn((2, 4150, 8, 128), device=device, dtype=torch.half, generator=rng)
    idx = torch.arange(32, device=device)
    q = torch.empty((1, 32, 32, 128), dtype=torch.half, device=device)
    tree = torch.zeros((3, 32), device=device, dtype=torch.long)
    paths = torch.zeros((32, 32), device=device, dtype=torch.int32)
    scratch = Scratch()
    for end in [0, 30, 31, 62, 63, 64, 95, 96, 1024, 2047, 4096]:
        k, v = table[:, : end + 1]
        # Every KV head is shared by four adjacent query heads.
        x = query.float().view(8, 4, 128)
        scores = (x @ k.transpose(0, 1).float().transpose(1, 2)) * (128**-0.5)
        ref = (scores.softmax(-1) @ v.transpose(0, 1).float()).view(32, 128)
        seen = None
        for length in [1, 2, 9, 16, 31, 32]:
            if length > end + 1:
                continue
            start = end - length + 1
            for fork in (False, True):
                # Scatter the path into nonadjacent tree slots. Poison every
                # sibling and all unwritten slots, including the tail of KV.
                slots = (idx[:length] * 31) // max(length - 1, 1) if fork else idx[:length]
                buf = torch.full_like(table, float("nan"))
                buf[:, :start].copy_(table[:, :start])
                buf[:, start + slots] = table[:, start : end + 1]
                q.fill_(float("nan"))
                q[0, slots] = query
                tree.zero_()
                tree[1, slots] = idx[:length]
                paths.fill_(0)
                paths[slots, :length] = slots.to(torch.int32)
                cache = SimpleNamespace(keys=buf[0], values=buf[1])
                y = scratch.apply(q, cache, idx + start, tree, paths if fork else None)
                value = y.view(32, 32, 128)[slots[-1]].clone()
                if seen is None:
                    assert float((value.float() - ref).norm() / ref.norm()) < 0.001
                    seen = value
                else:
                    assert torch.equal(value, seen), (end, length, fork)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_split_draft_uses_only_the_prefix_through_each_query():
    from benchmarks.nvfp4.attention import draft

    rng = torch.Generator(device="cuda").manual_seed(5090)
    opts = {"device": "cuda", "dtype": torch.bfloat16, "generator": rng}
    q = torch.randn((1, 32, 32, 128), **opts)
    scratch = Scratch()
    for n in [0, 1, 31, 32, 981, 1023, 4096, 8191]:
        pos = torch.arange(n, n + 32, device="cuda")
        kv = torch.randn((2, n + 128, 8, 128), **opts)
        kv[:, n + 32 :] = float("nan")
        cache = SimpleNamespace(keys=kv[0], values=kv[1])
        ref = draft(q, cache, pos, causal=True)
        y = scratch.draft(q, cache, pos, causal=True)
        assert y.shape == q.shape and y.dtype == q.dtype
        assert float((ref.float() - y.float()).norm() / ref.float().norm()) < 0.006
        # The second half of this draft cannot change the first half.
        kv[:, n + 16 : n + 32].neg_()
        again = scratch.draft(q, cache, pos, causal=True)
        assert torch.equal(y[:, :16], again[:, :16])
        assert not torch.equal(y[:, 16:], again[:, 16:])

"""Training labels must not change the draft's causal input or the verifier."""

import hashlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from benchmarks.nvfp4.benchmark import POLICIES
from benchmarks.nvfp4.bridge.data import sample
from benchmarks.nvfp4.bridge.fit import TEMPERATURE, derivative, weights
from benchmarks.nvfp4.bridge.prefixes import DEPTH, boundaries, windows
from benchmarks.nvfp4.spine import Draft


def test_sampling_excludes_evaluation_and_duplicate_prompts():
    columns = [[str(i) for i in range(1540)] for _ in range(2)]

    def encode(x):
        return [int(x.splitlines()[-1]), int("\n" in x)] + [0] * 23

    taken = {tuple(encode(str(i))) for i in range(20)}
    rows = sample(columns, encode, taken.copy())
    assert len(rows) == len({tuple(q["prompt"]) for q in rows}) == 2500
    assert not any(tuple(q["prompt"]) in taken for q in rows)
    for i in range(0, len(rows), 5):
        assert sum(row["group"] == "math" for row in rows[i : i + 5]) == 3
    with pytest.raises(ValueError, match="Insufficient"):
        sample([columns[0][:20], columns[1]], encode, set())


def test_boundaries_keep_exactly_one_anchor_per_pass():
    assert list(boundaries(5, 8, [2, 1, 4])) == [(5, 0, 7, 2), (5, 2, 5, 1), (5, 3, 4, 4)]
    assert list(boundaries(9, 1, [])) == []
    for steps in ([2, 1, 3], [2, 1, 5], [2, 0, 5], [33]):
        with pytest.raises(ValueError):
            list(boundaries(5, 8, steps))


def batch():
    rows = torch.tensor([[0, 5, 1, 7, 3], [16, 4, 2, 1, 1], [0, 5, 1, 7, 3]])
    return windows(rows, 8, 2, torch.arange(48))


def test_prefix_is_causal_and_masked_off_at_the_last_decision():
    x = batch()
    assert x.root.tolist() == [1, 18, 1]
    assert x.keep.sum(1).tolist() == [7, 1, 0]
    assert x.target[x.keep].tolist() == [2, 3, 4, 5, 6, 7, 8, 19]
    assert x.prev[x.keep].tolist() == [1, 2, 3, 4, 5, 6, 7, 18]
    assert x.positions[:, 0].tolist() == [6, 6, 6]
    assert x.indices.view(3, 8)[1].tolist() == [16, 17, 18, 19, 20, 21, 0, 0]
    for d in range(DEPTH):
        assert x.mask[1, 0, 0, d].tolist() == [True] * 6 + [False] * 2 + [
            j <= d for j in range(DEPTH)
        ]


def test_chunked_gradient_matches_cross_entropy_and_skips_padding():
    torch.manual_seed(5090)
    x = batch()
    hidden = torch.randn(3, DEPTH - 1, 13, requires_grad=True)
    head = torch.randn(48, 13)
    importance = weights(x, 0.06)
    assert importance.sum().item() == pytest.approx(1)
    assert importance[2] > importance[0] > importance[3] > 0
    loss = F.cross_entropy(
        hidden.flatten(0, 1) @ head.T / TEMPERATURE, x.target.flatten(), reduction="none"
    )
    (importance @ loss).backward()
    actual = derivative(hidden, head, x, 0.06, chunk=8)
    torch.testing.assert_close(actual, hidden.grad)
    assert not actual[~x.keep].count_nonzero()


def test_fitted_weights_change_only_the_bridge_and_cached_receiver(tmp_path):
    assert POLICIES["bridge4"] == dict(POLICIES["draft_mlp4"], fit_bridge=True)
    d = Draft.__new__(Draft)
    d.bias = torch.zeros(3, dtype=torch.bfloat16)
    d.writes = torch.ones(5, 4, 3, dtype=d.bias.dtype)
    d.send = torch.randn((9, 6), dtype=d.bias.dtype)
    p = SimpleNamespace(final_norm=torch.ones(4, dtype=d.bias.dtype), head=torch.ones(9, 4))
    d.gains = d.receiver_weights(p)
    updates = {"writes": d.writes + 1, "bias": d.bias + 1}
    path = tmp_path / "bridge.safetensors"
    save_file(updates, path)
    fit = d.corrected(p, path)
    assert fit.bridge_sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert fit.gains.equal(d.gains * 2) and d.gains.eq(4).all()
    assert fit.send is d.send
    assert d.bias.eq(0).all() and fit.bias.eq(1).all()
    for bad in [
        {"head": p.head},
        {"bias": d.bias.float()},
        {"writes": d.writes[:4]},
        {"bias": torch.full_like(d.bias, torch.nan)},
    ]:
        save_file({**updates, **bad}, path)
        with pytest.raises(ValueError):
            d.corrected(p, path)


def test_mask_fit_keeps_untrained_positions_and_other_drafts_unchanged():
    from benchmarks.nvfp4.bridge.model import Proposer

    assert POLICIES["mask4"] == dict(POLICIES["token_table4"], learn_masks=True)
    base = torch.randn((31, 8), dtype=torch.bfloat16)
    update = torch.zeros_like(base, dtype=torch.float32)
    update[:15] = 1
    net = SimpleNamespace(masking=base, delta={"masking": update})
    out = Proposer.merged(net)["masking"]
    assert out[:15].equal((base[:15].float() + 1.8).bfloat16())
    assert out[15:].equal(base[15:])


def test_mask_fit_requires_a_separate_checkpoint(tmp_path):
    draft = Draft.__new__(Draft)
    draft.bias = torch.zeros(3, dtype=torch.bfloat16)
    path = tmp_path / "bridge.safetensors"
    data = {"writes": draft.bias.clone(), "bias": draft.bias}
    save_file(data, path)
    with pytest.raises(ValueError):
        draft.corrected(None, path, learn_masks=True)
    save_file({**data, "masking": draft.bias.clone()}, path)
    with pytest.raises(ValueError):
        draft.corrected(None, path)

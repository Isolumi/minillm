"""Test counting and prefix boundaries in the crossed precision diagnostic."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks.forktree.native import WIDTH
from benchmarks.nvfp4.diagnostics.precision import LINKS, continuation, statistics


def test_change_counts_recoveries_separately_from_new_disagreements():
    gold = [1, 2, 3, 4]
    pred = {key: gold for pair in LINKS.values() for key in pair}
    pred["fp8_dense"] = [1, 2, 1, 8]
    pred["fp8_nvfp4"] = [0, 5, 3, 7]
    info = statistics([(gold, pred)])
    assert info["requests"] == 1 and info["decisions_after_prefill"] == 3
    assert info["methods"]["fp16_fp16"]["all_decisions_match"] == 1
    assert info["methods"]["fp8_nvfp4"]["first_mismatches"] == 1
    assert info["methods"]["fp8_nvfp4"]["decode_agreement"] == pytest.approx(1 / 3)
    delta = info["switches"]["use_shortlist_on_fp8_prompt"]
    assert delta["first_changed"] == 1 and delta["decode_changed"] == 3
    assert delta["fell_out_of_agreement"] == delta["recovered_agreement"] == 1
    assert delta["net_agreement_pp_95"] == [0, 0]
    assert info["switches"]["change_prompt_on_nvfp4"]["net_agreement_pp"] == pytest.approx(-200 / 3)


def test_precision_summary_rejects_missing_routes_and_ragged_predictions():
    gold = [1, 2]
    pred = {key: gold for pair in LINKS.values() for key in pair}
    with pytest.raises(ValueError, match="decode decision"):
        statistics([([1], {})])
    with pytest.raises(ValueError, match="Incomplete"):
        statistics([(gold, {**pred, "fp8_fp8": [1]})])
    pred.pop("fp8_dense")
    with pytest.raises(ValueError, match="Incomplete"):
        statistics([(gold, pred)])


@pytest.mark.parametrize("n", [1, WIDTH, WIDTH + 1, 2 * WIDTH + 3])
def test_continuation_advances_by_each_occupied_block_and_preserves_the_reference(n):
    p = SimpleNamespace(
        pos=torch.arange(WIDTH) + 21,
        lengths=torch.tensor([0, 21 + WIDTH]),
    )
    seen = []

    def copy_plan(root, tail):
        assert p.pos[0] == 21 + len(seen)
        assert len(tail) < WIDTH
        seen.extend([root, *tail])
        p.choices = torch.tensor([root, *tail]) + 1000
        p.dense = p.choices + 50

    p._copy_plan = copy_plan
    p.target_graph = SimpleNamespace(replay=lambda: None)
    ids = list(range(1, n + 1))
    a, b = continuation(p, ids, 3, second=0)
    assert seen == ids[:-1]
    assert a == [3] + [v + 1000 for v in seen]
    assert b == [0] + [v + 1050 for v in seen]
    assert p.lengths.tolist() == [0, 21 + WIDTH + n - 1]
    assert torch.equal(p.pos, torch.arange(WIDTH) + 21 + n - 1)

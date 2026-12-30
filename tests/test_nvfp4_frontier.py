import pytest
import torch

from benchmarks.nvfp4.diagnostics.frontier import (
    Pass,
    conditional_ranks,
    expected,
    outcomes,
    path,
    state,
    summarize,
    walk,
)


def test_previous_pass_selects_cost_table():
    assert [state(n) for n in (0, 1, 8, 9, 32)] == [0, 1, 1, 2, 2]


def test_a_saved_token_can_change_both_prefix_and_history():
    one = Pass((1,) * 4)
    two = Pass((2,) * 4)
    table = [(one,) * 3 for _ in range(12)]
    # The live path goes 8,1,1,1,1. The first repair goes directly to
    # prefix 9 AND selects the long-history rule there, saving an extra pass.
    table[0] = (Pass((8, 8, 9, 9), rank=3), one, one)
    table[9] = (one, one, two)
    assert [v.decisions() for v in walk(table)] == [8, 1, 1, 1, 1]
    assert [v.decisions(48) for v in walk(table, 48)] == [9, 2, 1]
    assert expected(table, lambda n, rank: rank <= 4, 0.25) == 4.5
    assert expected(table, lambda n, rank: rank == 1, 1) == 5


def test_paths_do_not_cross_siblings_or_claim_the_last_decision():
    nodes = [(23, 0, -1, 0), (7, 1, 0, 0), (8, 1, 0, 1), (9, 2, 2, 2), (2, 2, 1, 1)]
    assert path(nodes, [7, 9]) == [1]
    assert path(nodes, [7, 2]) == [1, 4]
    output = [23, 7, 2]
    data = outcomes([1, 2, 3], output, [[nodes] * 3] * 2, [[[1, 1]] * 3] * 2, {2, 7})
    assert data[0][0].decisions() == 2 and data[0][0].rank is None
    assert data[1][1].decisions() == 1


def test_rank_conditions_on_correct_parent_and_previous_history():
    ids = torch.tensor([[[7, 8], [9, 10]], [[10, 11], [12, 13]]])
    scores = torch.tensor([[[1, 2], [1, 4]], [[0, 1], [0, 1]]], dtype=torch.bfloat16)
    bias = torch.zeros(2, 2, 2, 2, dtype=torch.bfloat16)
    bias[0, 1, 1, 0] = 2
    costs = torch.ones(3, 3, 5)
    costs[2, 1, 1] = 2
    got = conditional_ranks([44, 8, 9], ids, scores, bias, costs)
    assert got[0] == [[1, 2], [1, 2], [1, 1]]
    assert got[1] == [[0, 0]] * 3


def test_replay_requires_all_prefixes_and_histories():
    with pytest.raises(ValueError, match="per decode prefix"):
        outcomes([1], [2, 3, 4], [], [], set())
    with pytest.raises(ValueError, match="history"):
        outcomes([1], [2, 3], [[]], [[]], set())


def test_copy_can_change_the_history_but_cannot_be_repaired():
    prompt = list(range(11))
    output = [*prompt, 22]
    choices = [[[(0, 0, -1, 0)]] * 3] * 11
    table = outcomes(prompt, output, choices, [[[0]] * 3] * 11, set())
    copied = table[7][1]
    assert copied.copied and copied.rank is None and copied.counts == (4,) * 4
    assert sum(step.decisions() for step in walk(table)) == 11


def test_estimate_keeps_first_token_and_empty_paths():
    table = [
        (Pass((1, 1, 2, 2), rank=2),) * 3,
        (Pass((1,) * 4),) * 3,
    ]
    row = {
        "output_ids": [8, 9],
        "terminal_id": 0,
        "block_lengths": [1, 1],
        "lookup_rounds": [False, False],
        "ttft_ms": 2,
        "total_ms": 10,
    }
    first_stop = {
        "output_ids": [],
        "terminal_id": 0,
        "block_lengths": [],
        "lookup_rounds": [],
        "ttft_ms": 1,
        "total_ms": 1,
    }
    result = summarize([(row, table), (first_stop, [])])
    assert result["width"][32]["speedup"] == 1
    assert result["outcomes"] == {"next_16_slots": 1, "stop_or_limit": 1}
    saved = result["one_more"]["any_miss"][1]
    assert saved["tokens_s"] == pytest.approx(2000 / 7)
    assert saved["break_even_us_per_pass"] == 4000
    row["block_lengths"] = [2]
    with pytest.raises(ValueError, match="recover"):
        summarize([(row, table)])


@pytest.mark.parametrize("count,copy", [(1, True), (1, False), (32, False)])
def test_rejects_unextendable_miss(count, copy):
    row = Pass((count,) * 4, copied=copy, rank=1)
    bad = [(row,) * 3] + [(Pass((1,) * 4),) * 3] * (count - 1)
    with pytest.raises(ValueError, match="completed"):
        expected(bad, lambda *_: True, 1)

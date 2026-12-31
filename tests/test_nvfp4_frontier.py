import pytest
import torch

from benchmarks.nvfp4.diagnostics.frontier import (
    Pass,
    calls_remaining,
    conditional_ranks,
    expected,
    outcomes,
    path,
    restart_effects,
    state,
    summarize,
    walk,
)


def test_previous_pass_selects_cost_table():
    assert [state(n) for n in (0, 1, 8, 9, 32)] == [0, 1, 1, 2, 2]


def test_finishing_one_decision_later_can_miss_a_long_continuation():
    def scenario(steps):
        return [
            (Pass((s,) * 4, rank=2 if i == 0 else None),) * 3
            for i, s in enumerate(steps)
        ]

    assert restart_effects(scenario([1, 4, 1, 1, 1])) == {
        "eligible": 1,
        "more": 1,
        "net_saved": -2,
    }
    assert restart_effects(scenario([1, 2, 1]))["same"] == 1
    assert restart_effects(scenario([1, 1, 1]))["fewer"] == 1
    assert not restart_effects([])


def test_restart_hindsight_recomputes_the_next_history_and_can_leave_a_token():
    steps = [[1, 1, 1] for _ in range(12)]
    steps[0] = [9, 9, 10]
    steps[8] = [1, 4, 1]
    assert calls_remaining(steps)[0][0] == 4
    assert calls_remaining(steps, give_back=1)[0][0] == 2
    assert calls_remaining(steps, choose_prices=True)[0][0] == 3
    assert calls_remaining(steps, give_back=31, choose_prices=True)[0][0] == 2
    assert calls_remaining([]) == [[0, 0, 0]]
    for row in ([1, 1], [1, 0, 1], [1, 1, 2]):
        with pytest.raises(ValueError, match="pass lengths"):
            calls_remaining([row])
    with pytest.raises(ValueError, match="entire pass"):
        calls_remaining(steps, give_back=32)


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
    assert result["one_boundary"] == {"eligible": 1, "fewer": 1, "net_saved": 1}
    assert result["hindsight"]["both"]["passes"] == 2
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


def test_oracle_replaces_an_unused_leaf_when_path_already_ends_in_last_slot():
    from benchmarks.nvfp4.diagnostics.repair import replace_leaf

    nodes = [[7, 10, 20, 30, 40, 50], [-1, 0, 0, 2, 1, 3]]
    # Output follows 7 -> 20 -> 30 -> 50. Remove 40, then attach 60.
    tree, links = replace_leaf(nodes, [20, 30, 50, 60, 70], 4)
    assert tree == [[7, 10, 20, 30, 50, 60], [0, 1, 1, 2, 3, 4], [1, 3, 5, 13, 29, 61]]
    assert links == [-1, 0, 0, 2, 3, 4]
    assert nodes[0][-2:] == [40, 50]
    with pytest.raises(ValueError, match="already present"):
        replace_leaf(nodes, [20, 30], 1)
    with pytest.raises(ValueError, match="unused slot"):
        replace_leaf(nodes, [20, 30, 50, 60], 4)


def test_live_path_repair_price_counts_only_net_pass_savings():
    from benchmarks.nvfp4.diagnostics.repair import price

    result = price(
        {
            "observed": {"passes": 12, "decisions": 20},
            "all": {"passes": 10, "decisions": 20, "repairs": 6},
        },
        5,
        29,
    )
    assert result["observed"]["projected_speedup"] == 1
    assert result["all"]["projected_speedup"] == pytest.approx(29 / 25)
    assert result["all"]["break_even_us"] == pytest.approx(400)


def test_repair_interval_conditions_on_prompt_mix():
    from benchmarks.nvfp4.diagnostics.repair import price

    counts = {
        "observed": {"passes": 12, "decisions": 30},
        "all": {"passes": 10, "decisions": 30},
    }
    # Each task has a single prompt, so stratified draws must preserve
    # both prompts even though their individual gains are very different.
    result = price(counts, 5, 29, strata=[[(3, 11, 4, 2)], [(2, 18, 8, 8)]])
    assert result["observed"]["interval95"]["projected_speedup"] == [1.0, 1.0]
    assert result["all"]["interval95"]["projected_speedup"] == pytest.approx(
        [29 / 25] * 2
    )
    assert result["all"]["interval95"]["break_even_us"] == pytest.approx([400] * 2)
    with pytest.raises(ValueError, match="Incomplete"):
        price(counts, 5, 29, strata=[[(5, 29, 12)]])


def test_oracle_can_only_extend_across_listed_parents():
    import torch

    from benchmarks.nvfp4.diagnostics.repair import extend

    class Search:
        def miss(self, depth, parent, child, previous):
            assert (parent, child, previous) == (10 + depth, 11 + depth, 7)
            return None, torch.tensor([1, 4, 8, 0][depth])

    nodes = [[10, 42, 43, 44, 45, 46], [-1, 0, 0, 1, 0, 0]]
    remaining = list(range(10, 16))
    for mode, size in [
        ("rank_one", 2),
        ("listed", 2),
        ("top_four_run", 3),
        ("listed_run", 4),
    ]:
        (tree, links), length = extend(
            mode, 0, Search(), nodes, remaining[1:], 1, remaining, 7
        )
        assert length == size
        assert tree[0][-1] == 9 + size
        assert tree[1][-1] == size - 1
        assert all(p < i for i, p in enumerate(links))
    assert extend("long", 0, Search(), nodes, remaining[1:], 1, remaining, 7) == (
        None,
        1,
    )


def test_repair_prices_new_and_repeated_tokens_separately():
    from benchmarks.nvfp4.diagnostics.recycling import token_source
    from benchmarks.nvfp4.diagnostics.repair import extend

    nodes = [[10, 42, 43, 44], [-1, 0, 0, 1]]
    seq = [7, 10, 11, 12, 11]
    for prompt, first, source in [
        ([], 7, "earlier_reply"),
        ([11], 11, "prompt_only"),
        ([], 11, "new_token"),
    ]:
        seq[2] = first
        assert token_source(prompt, seq, 2) == source
        for mode in ("repeated_token", "new_token"):
            tree, length = extend(
                mode, 0, None, nodes, seq[2:], 1, seq[1:], 2, source=source
            )
            fix = mode == ("new_token" if source == "new_token" else "repeated_token")
            assert length == 1 + fix
            assert (tree is not None) == fix

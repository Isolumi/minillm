import pytest

from benchmarks.nvfp4.diagnostics.recovery import expected_passes, missed_edges, price


def test_repair_preserves_copy_cap_and_depth_and_distinguishes_missing_tokens():
    paths = [([1, 2], 0), ([], 2), ([1, 7], 0), ([], 0), ([], 0)]
    ranks = [[1, 2], [3, 4], [2, 0], [9, 0], [1, 0]]
    edges = missed_edges(paths, ranks, 2, 4)
    assert edges == [(3, None), (2, None), (2, 0), (1, 9), (1, None)]
    assert expected_passes(edges, lambda n, r: r > 8, 1) == 2
    assert expected_passes(edges, lambda n, r: r == 0, 1) == 3
    assert price([{"block_lengths": [], "total_ms": 3, "output_ids": [5]}], [[]]) is None


def test_changing_the_start_of_a_pass_can_lose_a_long_continuation():
    # Ordinary step lengths 1 + 4. Repairing the first changes the path to 2 + 1 + 1 + 1.
    path = [(1, 1), (4, None), (1, 7), (1, 0), (1, None)]
    row = {"block_lengths": [1, 4], "total_ms": 10, "ttft_ms": 2, "output_ids": [1] * 5}
    report = price([row], [path])
    assert report["observed_tokens_s"] == 500
    a, b, c = report["scenarios"]["rank_1_to_4"]
    assert [x["expected_passes"] for x in (a, b, c)] == [2.5, 3, 4]
    assert c["break_even_us_per_pass"] == -2000
    assert c["tokens_s"] == pytest.approx(5000 / 18)
    with pytest.raises(ValueError, match="boundaries"):
        price([{**row, "block_lengths": [2, 3]}], [path])


def test_break_even_cost_charges_the_new_pass_count_and_keeps_prefill():
    row = {"block_lengths": [1, 1, 1], "total_ms": 15, "ttft_ms": 3, "output_ids": [1] * 4}
    path = [(1, 0), (1, 1), (1, None)]
    report = price([row], [path])
    _, half, all_fixed = report["scenarios"]["any_miss"]
    assert half["expected_passes"] == pytest.approx(2.25)
    assert all_fixed["expected_passes"] == 2
    assert all_fixed["tokens_s"] == pytest.approx(4000 / 11)
    assert all_fixed["break_even_us_per_pass"] == 2000

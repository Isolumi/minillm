from collections import Counter, defaultdict

import pytest

from benchmarks.nvfp4.diagnostics.confidence import events, label, observe


def row():
    return {
        "output_ids": list(range(10)),
        "terminal_id": 151645,
        "block_lengths": [1, 4, 2, 3],
        "lookup_rounds": [False, False, True, False],
    }


def test_count_real_misses_separately_from_last_token_and_capacity():
    assert list(events(row(), 3)) == [
        ("miss", 0),
        ("accepted", 0),
        ("accepted", 1),
        ("accepted", 2),
        ("depth_limit", 3),
        ("copy", 0),
        ("copy", 1),
        ("accepted", 0),
        ("accepted", 1),
        ("end_or_cap", 2),
    ]
    capped = dict(row(), terminal_id=None, output_ids=list(range(11)))
    assert list(events(capped, 3)) == list(events(row(), 3))
    with pytest.raises(ValueError, match="length"):
        list(events(row(), 2))
    with pytest.raises(ValueError, match="Missing"):
        list(events(dict(row(), terminal_id=None), 3))


def test_margin_buckets_use_actual_selected_tokens():
    stats = [(0.05, -0.1), (0.25, 0.1)] + [(0.99, 7)] * 8
    counts = defaultdict(Counter)
    observe(counts, row(), 3, stats, set(range(2, 10)), lambda token: label(str(token)))
    assert counts["totals"] == {
        "accepted": 5,
        "miss": 1,
        "copy": 2,
        "depth_limit": 1,
        "end_or_cap": 1,
    }
    assert counts["first_probability/below_25"] == {"miss": 1}
    assert counts["probability/25_to_50"] == {"accepted": 1}
    assert counts["probability/99_and_up"] == {"accepted": 4}
    assert counts["vocabulary/outside"] == {"miss": 1}
    assert counts["token/number"] == {"accepted": 5, "miss": 1}
    assert counts["dense_margin_below_0.125"] == {"accepted": 1, "miss": 1}
    with pytest.raises(ValueError, match="Unreachable"):
        observe(counts, row(), 3, stats, set(), str)
    with pytest.raises(ValueError, match="Invalid"):
        observe(counts, row(), 3, [(float("nan"), 1)], set(), str)

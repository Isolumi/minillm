import pytest

from benchmarks.nvfp4.diagnostics.shortlist import OPTIONS, paths, summarize


def blank(length):
    return [[[0] * 3 for _ in OPTIONS] for _ in range(length)]


def test_each_intervention_follows_its_own_prefix_history():
    output = list(range(16))
    tape = blank(15)
    tape[0][0][0] = 1
    tape[2][0][1] = 5
    tape[8][0][1] = 7
    tape[0][1][0] = 8
    tape[9][1][2] = 2
    tape[12][1][1] = 1
    control, added, neutral, *_ = paths([], output, tape)
    assert control == ([2, 6, 7], [False] * 3)
    assert added == ([9, 3, 2, 1], [False] * 4)
    assert neutral == ([1] * 15, [False] * 15)


def test_lookup_overrides_proposals_and_caps_at_terminal_decision():
    output = list(range(12))
    tape = blank(11)
    for steps, copied in paths(output, output, tape):
        assert steps == [1] * 7 + [4]
        assert copied == [False] * 7 + [True]
    assert next(paths([], [7], [])) == ([], [])
    with pytest.raises(ValueError, match="decode prefix"):
        next(paths([], output, tape[:-1]))
    tape[0][0][0] = 32
    with pytest.raises(ValueError, match="accepted prefix"):
        next(paths([], output, tape))


def test_projection_keeps_first_token_cost_and_weights_requests_by_duration():
    rows = [
        (
            {"block_lengths": [2, 2], "total_ms": 8, "ttft_ms": 2},
            [2] + [1] * (len(OPTIONS) - 1),
        ),
        ({"block_lengths": [], "total_ms": 1, "ttft_ms": 1}, [0] * len(OPTIONS)),
    ]
    result = summarize(rows)
    assert result["decisions"] == 4
    first, second, *_ = result["scenarios"]
    assert first["fixed_cost_ratio"] == 1
    assert second["fixed_cost_ratio"] == 9 / 6
    assert first["passes"] == 2 and second["passes"] == 1

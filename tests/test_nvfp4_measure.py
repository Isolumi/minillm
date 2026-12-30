from types import SimpleNamespace

import pytest

from benchmarks.forktree.engine import REQUEST
from benchmarks.nvfp4 import measure


def test_personal_prompt_rotates_order_and_excludes_warmups():
    calls = []
    prompt = [9, 12]

    def make(key):
        def run(ids, limit):
            assert ids == prompt
            calls.append((key, limit))
            return [9, REQUEST["stop_ids"][0]], {
                "ttft_ms": 1.0,
                "block_lengths": [1],
                "lookup_rounds": [False],
            }

        return run

    a, b = make("a"), make("b")
    results = measure.compare({"a": a, "b": b}, prompt, 50, 2)
    assert calls == [("a", 32), ("b", 32), ("a", 50), ("b", 50), ("b", 50), ("a", 50)]
    assert len(results["a"]) == len(results["b"]) == 2
    assert results["a"][0]["output_ids"] == [9]


def test_personal_prompt_reports_pass_cost_and_separates_stops():
    tok = SimpleNamespace(decode=lambda ids, **kw: str(ids))
    r = {
        "output_ids": [1, 2, 3, 4],
        "terminal_id": 8,
        "block_lengths": [3, 1],
        "lookup_rounds": [True, False],
        "total_ms": 7.0,
        "ttft_ms": 3.0,
    }
    data = measure.summary([r, dict(r, total_ms=9.0)], dict(r, terminal_id=None), tok)
    assert not data["matches_first_policy"]
    assert data["tokens_per_second"] == 500
    assert data["ms_per_pass"] == 2.5
    assert data["accepted_per_pass"] == 1
    assert data["prompt_copy_passes"] == 1
    with pytest.raises(ValueError, match="boundaries"):
        measure.summary([r, dict(r, block_lengths=[2, 2])], r, tok)
    stop = dict(r, output_ids=[], block_lengths=[], lookup_rounds=[])
    result = measure.summary([stop], stop, tok)
    assert result["matches_first_policy"] and result["tokens_per_second"] == 0
    assert result["accepted_per_pass"] is result["ms_per_pass"] is None


@pytest.mark.parametrize(
    "size,limit,repeats", [(0, 1, 1), (1, 0, 1), (1, 1, 0), (measure.CONTEXT, 1, 1)]
)
def test_personal_prompt_validates_before_loading_weights(size, limit, repeats):
    with pytest.raises(ValueError, match="fit the formatted prompt"):
        measure.validate([14] * size, limit, repeats)

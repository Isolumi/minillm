"""Check tqLLM's two stops, native timer, and response framing without a GPU."""

import pytest

from benchmarks.nvfp4.comparison import rival, tqllm


def timed(monkeypatch, row):
    elapsed = iter([1.0, 1.025])
    monkeypatch.setattr(rival.time, "perf_counter", lambda: next(elapsed))
    return rival.measure(
        [{"index": 5, "prompt": [1, 2]}],
        3,
        lambda *_: tqllm.decode(row),
        native_timer=True,
    )[0]


@pytest.mark.parametrize("ending", (151643, 151645, None))
def test_native_time_has_the_same_boundaries_including_the_final_token(
    monkeypatch, ending
):
    reply = f"TOKENS 23.8 5.7 0 1 3 1 42 7 {ending or 15}"
    row = timed(monkeypatch, reply)
    assert row["total_ms"] == 23.8
    assert row["roundtrip_ms"] == pytest.approx(25.0)
    assert row["ttft_ms"] == 5.7
    assert row["terminal_id"] == ending
    assert row["output_ids"] == ([42, 7] if ending else [42, 7, 15])
    assert (row["rounds"], row["drafted"], row["accepted_drafts"]) == (1, 3, 1)


@pytest.mark.parametrize(
    "reply",
    [
        "TOKENS 26 2 0 1 3 1 7 151645",  # More time than the enclosing clock.
        "TOKENS 23 nan 0 1 3 1 7 151645",
        "TOKENS 23 2 1 1 3 1 7 151645",  # Prefix reuse.
        "TOKENS 23 2 0 1 3 1 7",  # Missing stop.
        "TOKENS 23 2 0 1 3 1 7 151643 8",
        "TOKENS 23 2 0 1 3 1 7 151936 151645",
        "TOKENS 23 2 0 1 3 4 7 151645",
    ],
)
def test_reject_invalid_launches(monkeypatch, reply):
    with pytest.raises(ValueError):
        timed(monkeypatch, reply)


def test_partial_native_reply_fails():
    with pytest.raises(RuntimeError):
        tqllm.decode("TOKENS 1.0")

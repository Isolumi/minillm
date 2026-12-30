"""The context sweep keeps the original benchmark capacity and held-out inputs separate."""

import json

import pytest

from benchmarks.forktree.engine import CONTEXT, Prototype
from benchmarks.nvfp4.comparison import span
from benchmarks.nvfp4.comparison.protocol import validate


def test_template_exercises_same_keys_at_different_distances():
    class Text:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def encode(self, text, **kwargs):
            return list(text.encode("ascii"))

    a = span.questions(Text(), 512, 12)
    b = span.questions(Text(), 1024, 12)
    assert a == span.questions(Text(), 512, 12)
    assert [r["answers"] for r in a] == [r["answers"] for r in b]
    for row in a + b:
        lines = bytes(row["prompt"]).decode("ascii").splitlines()
        codes = dict(line.split() for line in lines[1 : lines.index("")])
        order = lines[-1].split("for orders ")[1].split(".")[0].split(", ")
        assert [int(codes[k]) for k in order] == row["answers"]


def test_span_measure_checks_stops_answers_and_prefix_cache():
    class Text:
        def decode(self, ids):
            return "\n".join(map(str, ids))

    rows = [{"index": 0, "prompt": [4] * 2000, "answers": [104511, 120275]}]

    def call(prompt, n):
        ids = [104511, 120275, span.rival.STOP[0]][:n]
        return ids, {
            "ttft_ms": 1e-8,
            "block_lengths": [2] if n > 1 else [],
            "lookup_rounds": [False] if n > 1 else [],
        }

    trial = span.measure({"group": rows}, call, "engine", {}, 2176)
    batch = json.loads(json.dumps(trial))["groups"]["group"]
    result = span.stats(Text(), "group", batch, rows, 2176)
    assert result["decisions_per_pass"] == 2
    assert result["all_codes_in_order"] == 1
    assert result["positions"] == result["correct_positions"] == 2
    # Capacity is explicit for this diagnostic only. Normal study limits still apply.
    with pytest.raises(ValueError):
        validate(dict(batch, limit=128), "group", rows, batch["runs"]["128"], limit=128)
    batch["runs"]["1"][0]["cached_tokens"] = 10
    with pytest.raises(ValueError):
        span.stats(Text(), "group", batch, rows, 2176)


@pytest.mark.parametrize("capacity", [CONTEXT - 1, 32737, True, 8192.5])
def test_context_limits_precede_checkpoint_or_gpu_access(capacity):
    with pytest.raises(ValueError, match="context"):
        Prototype(None, None, capacity=capacity)

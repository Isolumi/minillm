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
    extra = span.questions(Text(), 512, 12, n=16, start=span.REPEATS)
    assert len(extra) == 16
    assert not {r["index"] for r in a} & {r["index"] for r in extra}
    assert not {tuple(r["prompt"]) for r in a} & {tuple(r["prompt"]) for r in extra}
    for row in a + b + extra:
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


def test_report_cross_checks_the_two_optional_controls(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from benchmarks.nvfp4.benchmark import POLICIES
    from minillm import tokenizer

    data = {"512-1": [{"index": 7, "prompt": [25] * 512, "answers": [100111]}]}
    monkeypatch.setattr(span, "inputs", lambda model, longest: data)
    monkeypatch.setattr(
        tokenizer,
        "tokenizer",
        lambda _: SimpleNamespace(decode=lambda ids: str(ids[0])),
    )

    def record(label, config, code):
        name = tmp_path / label
        trial = span.measure(
            data,
            lambda prompt, n: ([code, span.rival.STOP[0]][:n], {}),
            label,
            config,
            640,
        )
        name.write_text(json.dumps(trial))
        return name

    ours = record("spine4", POLICIES["spine4"], 100111)
    rival = record(
        "rival",
        {
            "max_model_len": 640,
            "enable_prefix_caching": False,
            "input_tokenizer_revision": span.rival.REQUEST["revision"],
        },
        100112,
    )
    args = SimpleNamespace(
        model=None,
        longest=512,
        files=(ours, rival),
        reference=record("reference", span.REFERENCE, 100111),
        compact=record("compact", POLICIES["compact"], 100112),
    )
    report = span.report(args)
    group = report["groups"]["512-1"]
    assert group["compact"]["correct_positions"] == 0
    assert group["reference"]["all_codes_in_order"] == 1
    assert group["reference"]["candidate_equal_replies"] == 1
    assert group["compact"]["candidate_equal_replies"] == 0
    assert group["reference"]["rival_equal_replies"] == 0
    assert group["compact"]["rival_equal_replies"] == 1
    args.reference = args.compact
    with pytest.raises(ValueError, match="configuration"):
        span.report(args)


def test_prompt_profile_counts_multi_kernel_products_once():
    from benchmarks.nvfp4.diagnostics.prompt import group, timeline

    layer = [
        "_normalize_pack",
        "matmul",
        "reduce",
        "_epilogue",
        "sdpa",
        "_per_row",
        "out",
        "_restore",
        "_normalize_pack",
        "up",
        "_gate_rows",
        "down",
        "reduce",
        "_restore",
    ]
    trace = ["embedding", *(layer * 36), "first", "draft_context"]
    data = group(trace, [1.0] * len(trace))
    assert data["total"] == len(trace) == sum(v for k, v in data.items() if k != "total")
    assert data["qkv"] == data["down"] == 72
    assert data["other"] == 1
    assert data["attention"] == data["out"] == data["gate_up"] == 36
    assert data["first_token_and_features"] == 2

    events = [(name, 1, i * 1000, (i + 1) * 1000) for i, name in enumerate(trace[:-1])]
    # A draft cache kernel overlaps the final QKV projection and ends
    # halfway through its reduction. Charge that shared time once.
    j = 1 + 35 * len(layer) + 1
    events.insert(j + 1, ("draft_context", 2, j * 1000 + 500, j * 1000 + 1500))
    costs = timeline(events)
    assert costs["overlap"] == 1 and costs["kernel_sum"] == len(trace)
    assert costs["total"] == len(trace) - 1
    assert costs["qkv"] == 71.5 and costs["first_token_and_features"] == 1.5

    fused = []
    times = []
    for name in trace:
        if name == "_normalize_pack" and fused[-1] == "_restore":
            fused[-1] = "_restore_pack"
            times[-1] += 1.0
        else:
            fused.append(name)
            times.append(1.0)
    assert fused.count("_restore_pack") == 71
    assert group(fused, times) == data
    with pytest.raises(ValueError):
        group(trace[len(layer) :], [1.0] * (len(trace) - len(layer)))


def test_attention_timing_prices_passes_and_prompt_cost_separately():
    from benchmarks.nvfp4.diagnostics.scaling import wall_times

    def sample(ms):
        return {
            "total_ms": ms,
            "ttft_ms": 10,
            "output_ids": [1, 2],
            "terminal_id": 3,
            "block_lengths": [1, 1],
        }

    data = {"other": [sample(20), sample(20)], "normal": [sample(30), sample(30)]}
    result = wall_times(data)
    assert result["normal"]["request_ratio_95"] == [1.0, 1.0]
    assert result["other"]["wall_ms_per_pass"] == 5
    assert result["other"]["request_ratio_95"] == [1.5, 1.5]
    assert result["other"]["decode_ratio_95"] == [2.0, 2.0]
    assert result["other"]["identical_to_normal"] == 2
    with pytest.raises(ValueError, match="decode passes"):
        wall_times({"normal": [sample(10)]})


def test_full_collection_tracer_does_not_outlive_the_replay():
    import gc

    from benchmarks.nvfp4.diagnostics.scaling import collections

    original = list(gc.callbacks)
    with pytest.raises(RuntimeError), collections(True) as pauses:
        gc.collect(2)
        assert len(pauses) == 1 and pauses[0] > 0
        raise RuntimeError("Stopped profiling")
    assert gc.callbacks == original
    with collections(False) as pauses:
        assert gc.callbacks == original
        assert pauses == []

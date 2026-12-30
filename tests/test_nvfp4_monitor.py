import ast
from pathlib import Path

import pytest

from benchmarks.nvfp4.comparison.monitor import consumption


def test_comparison_scripts_parse_in_the_python_312_rival_environments():
    from benchmarks.nvfp4 import comparison

    for source in Path(comparison.__file__).parent.glob("*.py"):
        ast.parse(source.read_text(), str(source), feature_version=(3, 12))


def test_interval_uses_gpu_energy_delta_and_excludes_stop():
    rows = [
        {"output_ids": [1, 2], "terminal_id": 151645},
        {"output_ids": [3, 4, 5], "terminal_id": None},
    ]
    assert consumption(1800000, 2100000, 1.5, rows) == {
        "interval_s": 1.5,
        "visible_tokens": 5,
        "gpu_joules": 300,
        "mean_gpu_w": 200,
        "gpu_joules_per_visible_token": 60,
    }
    assert consumption(None, None, 1.5, rows) is None
    with pytest.raises(ValueError, match="counter"):
        consumption(100, 50, 1.5, rows)


def test_cpu_playback_checks_original_request():
    from benchmarks.nvfp4.diagnostics.frontend import Playback, reconstruct

    class Fake:
        def decode(self, ids, **kwargs):
            return bytes(ids).decode()

        def encode(self, text, **kwargs):
            return list(text.encode())

        def apply_chat_template(self, messages, **kwargs):
            return "USER\n" + messages[0]["content"] + "\nANSWER\n"

    prompt = list(b"USER\nThe Lakers!\nANSWER\n")
    assert reconstruct(Fake(), prompt) == "The Lakers!"
    with pytest.raises(ValueError, match="user turn"):
        reconstruct(Fake(), prompt[1:])
    p = Playback()
    p.prompt, p.outputs, p.limit = prompt, [1, 2, 3], 3
    assert p.generate(prompt, 3) == [1, 2, 3]
    with pytest.raises(ValueError):
        p.generate(prompt, 2)


def test_inter_request_probe_compares_equal_work_in_shuffled_order(monkeypatch):
    from contextlib import nullcontext

    from benchmarks.nvfp4.comparison import idle

    events = []
    t = 0

    def tick(gap):
        nonlocal t
        events.append(gap)
        t += gap

    monkeypatch.setattr(
        idle, "clocks", lambda: nullcontext(lambda: {"graphics_mhz": 2, "memory_mhz": 3})
    )
    monkeypatch.setattr(idle, "time", type("Clock", (), {"sleep": tick, "perf_counter": lambda: t}))
    inputs = {
        k: [{"prompt": [3] * (i + 1), "index": i} for i in reversed(range(12))]
        for k in ("instructions", "math")
    }
    assert [r["index"] for k, r in idle.subset(inputs) if k == "math"] == [1, 3, 5, 7, 9, 11]

    def fake(prompt, cap):
        return [0] * cap, {}

    data = idle.experiment("test", {}, inputs, fake)
    count = 2 * idle.PER_GROUP
    assert len(data["samples"]) == count * len(idle.CAPS) * len(idle.PAUSES_MS)
    assert sorted(set(events)) == [0.25, 5]
    assert data["summary"]["1"]["5000"]["requests"] == count
    assert data["summary"]["32"]["0"]["median_memory_before_mhz"] == 3
    for row in data["samples"]:
        assert row["elapsed_pause_ms"] == pytest.approx(row["pause_ms"])
        row["total_ms"] = 10 + row["pause_ms"] / 1000
    assert idle.summarize(data["samples"])["32"]["5000"]["median_paired_delta_ms"] == 5

    data["samples"][0]["index"] = -1
    with pytest.raises(ValueError, match="Unpaired"):
        idle.summarize(data["samples"])


def test_inter_request_probe_requires_stable_caps_and_stops(monkeypatch):
    from contextlib import nullcontext

    from benchmarks.nvfp4.comparison import idle

    monkeypatch.setattr(idle, "clocks", lambda: nullcontext(dict))
    monkeypatch.setattr(
        idle, "time", type("Clock", (), {"sleep": lambda _: None, "perf_counter": lambda: 0.0})
    )
    inputs = {
        key: [{"index": i, "prompt": [0]} for i in range(6)] for key in ("instructions", "math")
    }
    seq = iter(range(50))

    def fake(prompt, cap):
        return [next(seq)] * cap, {}

    with pytest.raises(ValueError, match="different outputs"):
        idle.experiment("test", {}, inputs, fake)


def test_minute_repeats_after_idle_without_clock_polling(monkeypatch):
    from contextlib import nullcontext

    from benchmarks.nvfp4.comparison import idle

    elapsed = 0
    reads = []

    def tick(duration):
        nonlocal elapsed
        elapsed += duration

    def read():
        reads.append(elapsed)
        return {"graphics_mhz": 123}

    monkeypatch.setattr(idle, "clocks", lambda: nullcontext(read))
    monkeypatch.setattr(
        idle, "time", type("Clock", (), {"sleep": tick, "perf_counter": lambda: elapsed})
    )
    inputs = {
        group: [{"index": i, "prompt": [3] * (93 + i)} for i in range(6)]
        for group in idle.limits.GROUPS
    }
    data = idle.minute("test", None, inputs, lambda prompt, cap: ([7] * cap, {}))
    assert data["prompt_size"] == 96
    assert elapsed == 120 and max(reads) == 60
    for trial, polled in zip(data["series"], [True, False], strict=True):
        assert trial["polled"] is polled
        for segment, gap in zip(trial["segments"], [0, 60], strict=True):
            assert segment["wanted"] == segment["waited"] == gap
            assert bool(segment["clocks"]) is polled
            assert len(segment["requests"]) == 6
            assert all(bool(r[1]) is polled for r in segment["requests"])


def test_capture_payback_counts_all_requests_and_separates_fusion():
    from benchmarks.nvfp4.diagnostics.footprint import payback

    # Two covered calls save 4 ms total compared with ordinary prefill.
    # The other six have no graph. Fusion alone is slightly faster here.
    report = payback(0.1, 8, [[5.0, 2.0, 2.0], [4.0, 2.5, 3.0]])
    assert report["covered"] == 2
    assert report["captured_mean_ms"] == 2.5
    assert report["vs_ordinary"] == {
        "faster": 2,
        "mean_saved_ms_per_request": 0.5,
        "requests_to_recover_capture": 200,
    }
    assert report["vs_fused"]["requests_to_recover_capture"] is None
    assert payback(0.3, 6, []) == {"covered": 0, "requests": 6}
    with pytest.raises(ValueError):
        payback(0.3, 0, [[1, 1, 1]])

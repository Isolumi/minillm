"""CPU-capable checks for the examples and the saved benchmark evidence."""
import json
from pathlib import Path

import pytest

from guide import baseline
from guide.baseline import summary


def test_recorded_runs_are_matched_and_exclude_warmups():
    def read(name):
        return json.loads((Path("benchmarks/baseline") / f"{name}.json").read_text())

    request = read("request")
    checked = read("verified")
    assert baseline.digest(baseline.REQUEST) == checked["inputs"]["benchmarks/guide/request.json"]
    assert len(request["ids"]) == 1024
    assert len(checked["ids"]) == len(checked["logit_errors"]) == request["max_tokens"] == 128
    for engine in ["minillm", "vllm"]:
        run = read(engine)
        assert run["inputs"] == checked["inputs"]
        assert run["context"] == 1152 and run["prefix_reuse"] is False
        assert run["dtype"] == run["kv_dtype"] == "float16"
        assert [r["warmup"] for r in run["rows"]] == [True] * 5 + [False] * 30
        assert all(r["output_ids"] == checked["ids"] for r in run["rows"])
        times = [r["total_ms"] for r in run["rows"][5:]]
        assert summary(times) == run["stats"]["total_ms"]
        assert run["stats"]["tokens_per_second"] == pytest.approx(3_840_000 / sum(times))


def test_run_selection_and_overwrite_protection(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "RUNS", tmp_path)
    assert baseline.latest_run() is None
    baseline.compare(recorded=True)
    for name in ["20260101", "20260301", "20260201"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "verified.json").write_text("{}")
    assert baseline.latest_run() == tmp_path / "20260301"
    report = baseline.latest_run() / "minillm.json"
    report.write_text("untouched")
    with pytest.raises(FileExistsError):
        baseline.benchmark("minillm")
    assert report.read_text() == "untouched"
    (baseline.latest_run() / "verified.json").write_text('{"inputs": {}}')
    with pytest.raises(ValueError, match="Source or request changed"):
        baseline.benchmark("vllm")

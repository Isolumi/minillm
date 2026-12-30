"""The experimental HTTP path must keep the API contract and release native handles."""

import importlib
import json
import sys
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from benchmarks.forktree.native import CONTEXT
from benchmarks.nvfp4 import benchmark as bm
from benchmarks.nvfp4 import runtime
from benchmarks.nvfp4.diagnostics.loopback import call, connection, trial_policy
from minillm.runner import ContextLimitExceeded, Runner


def test_service_policy_has_the_measured_prompt_and_draft_configuration():
    cfg = bm.POLICIES[runtime.POLICY]
    assert cfg["prompt_tiles"] and cfg["output_buckets"] and cfg["reduced_first"]
    assert cfg["learn_masks"] and cfg["first_qkv"] and cfg["kind"] == "spine"


@pytest.mark.parametrize("cap", [0, -1, True, CONTEXT + 1])
def test_invalid_capacity_fails_before_any_model_load(cap):
    with pytest.raises(ValueError, match="capacity"):
        runtime.NVFP4Runner.from_pretrained(capacity=cap)


def test_requires_sm120_and_prepared_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="SM120"):
        runtime.NVFP4Runner.from_pretrained()
    with pytest.raises(FileNotFoundError, match="forktree.so"):
        runtime._load(tmp_path, tmp_path, tmp_path, tmp_path)


def test_reject_unknown_mlp_and_incomplete_dual_fit(tmp_path):
    paths = [tmp_path] * 4
    with pytest.raises(ValueError, match="MINILLM_NVFP4_MLP"):
        runtime._load(*paths, mlp="unknown")
    (tmp_path / "calibration").mkdir()
    for name in (
        "forktree.so",
        "nvfp4.so",
        "spine.so",
        "three.so",
        "calibration/manifest.json",
        "output.safetensors",
        "masks.safetensors",
        "spine.safetensors",
    ):
        (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError, match="three-dual/manifest.json"):
        runtime._load(*paths, mlp="dual3")


def test_dual_api_replay_requires_the_same_weights_and_mode(tmp_path, monkeypatch):
    from benchmarks.nvfp4.diagnostics import three

    work = tmp_path
    (work / "three-dual").mkdir()
    (work / "three-dual/manifest.json").write_text("fit")
    (work / "three.so").write_bytes(b"lib")
    args = Mock(dual=True, policy=runtime.POLICY, work=work)
    config = {"base": runtime.POLICY, "mlp_bytes": 123}
    settings = Mock(return_value=config)
    monkeypatch.setattr(three, "settings", settings)
    server = Mock()
    metadata = {
        "dual_tables": True,
        "three_fit_sha": three.sha(work / "three-dual/manifest.json"),
        "three_sha": three.sha(work / "three.so"),
    }
    trial = {"environment": metadata, "policies": {"all": config}}
    assert trial_policy(args, trial, server) == "all"
    settings.assert_called_once_with("all", server.engine.runner.engine)
    for name, val in (
        ("dual_tables", False),
        ("three_fit_sha", "other"),
        ("three_sha", "other"),
    ):
        with pytest.raises(ValueError, match="dual-table"):
            trial_policy(args, dict(trial, environment={**metadata, name: val}), server)
    args.dual = False
    with pytest.raises(ValueError, match="DSpine"):
        trial_policy(args, trial, server)


@pytest.mark.parametrize("mlp", [None, "dual3"])
def test_loads_the_configured_artifacts_on_a_dedicated_stream(
    monkeypatch, tmp_path, mlp
):
    engine = Mock(eos=(3, 7))
    load = Mock(return_value=engine)
    stream = object()
    guard = Mock(side_effect=lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", guard)
    monkeypatch.setattr(runtime, "_load", load)
    for key in ("FORK", "PCTREE", "NVFP4"):
        monkeypatch.setenv(f"MINILLM_{key}_WORK", str(tmp_path / key))
    if mlp is None:
        monkeypatch.delenv("MINILLM_NVFP4_MLP", raising=False)
    else:
        monkeypatch.setenv("MINILLM_NVFP4_MLP", mlp)
    runner = runtime.NVFP4Runner.from_pretrained(tmp_path)
    assert runner.capacity == CONTEXT and runner.eos_ids == {3, 7}
    load.assert_called_once_with(
        tmp_path, tmp_path / "FORK", tmp_path / "PCTREE", tmp_path / "NVFP4", mlp=mlp or "nvfp4"
    )
    guard.assert_called_once_with(stream)
    engine.generate.return_value = ([2, 3], {"block_lengths": [1]})
    assert runner.generate([1] * (CONTEXT - 2), 2) == [2, 3]
    guard.assert_called_with(stream)
    assert guard.call_count == 2
    with pytest.raises(ContextLimitExceeded):
        runner.generate([1] * (CONTEXT - 1), 2)
    with pytest.raises(ValueError, match="nonempty"):
        runner.generate([], 1)
    with pytest.raises(ValueError, match="positive"):
        runner.generate([1], 0)
    runner.close()
    runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner.generate([1], 1)
    engine.generate.assert_called_once()
    engine.close.assert_called_once_with()


def test_opt_in_http_uses_one_nvfp4_runner_and_closes_it(monkeypatch):
    tok = Mock()
    tok.encode.return_value = [11, 12]
    tok.decode.return_value = "Toronto"
    native = Mock(eos=(3, 7))
    native.generate.side_effect = [([2, 7], {}), ([2], {})]
    runner = runtime.NVFP4Runner(native, None, 4)
    load = Mock(return_value=runner)
    monkeypatch.setattr(runtime.NVFP4Runner, "from_pretrained", load)
    monkeypatch.setattr(Runner, "from_pretrained", Mock(side_effect=AssertionError))
    monkeypatch.setattr("minillm.inference.tokenizer", lambda _: tok)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setenv("MINILLM_BACKEND", "nvfp4")
    monkeypatch.setenv("MINILLM_CONTEXT_LENGTH", "4")
    monkeypatch.setenv("MINILLM_MODEL_PATH", "models/qwen")
    monkeypatch.setenv("MINILLM_MODEL_NAME", "test")
    server = importlib.import_module("minillm.server")
    try:
        with connection(server.app) as client:
            a, _ = call(client, "test", "First", 2)
            assert a["status"] == "completed" and a["usage"]["total_tokens"] == 4
            payload = {"model": "test", "input": "Overflow", "max_output_tokens": 3}
            client.request(
                "POST",
                "/v1/responses",
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
            response = client.getresponse()
            assert response.status == 400
            assert "too long" in json.loads(response.read())["detail"]
            b, _ = call(client, "test", "Last", 1)
            assert b["status"] == "incomplete" and b["usage"]["output_tokens"] == 1
            assert native.generate.call_count == 2
            native.close.assert_not_called()
        load.assert_called_once_with("models/qwen", capacity=4)
        native.close.assert_called_once_with()
    finally:
        sys.modules.pop("minillm.server", None)

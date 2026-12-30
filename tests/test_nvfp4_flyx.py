import sys
from types import ModuleType, SimpleNamespace

import pytest

from benchmarks.nvfp4.comparison import flyx


def scales():
    return [f"model.layers.{i}.self_attn.{a}_proj.{a}_scale" for i in range(36) for a in "kv"]


def test_flyx_preserves_tensor_order_and_quantization_parameters():
    weights = ["a.weight", "a.weight_scale", "a.input_scale", "b.weight"]
    assert flyx.target_tensors([*weights[:2], *scales(), *weights[2:]]) == weights
    for invalid in [scales()[1:], [*scales(), "extra.k_scale"]]:
        with pytest.raises(ValueError, match="calibration scales"):
            flyx.target_tensors(invalid)


def test_flyx_export_restores_converter_on_failure(tmp_path, monkeypatch):
    class Weights:
        def names(self):
            return [*scales(), "q.weight"]

    def convert(*args, **kwargs):
        assert Weights().names() == ["q.weight"]
        raise RuntimeError("failed conversion")

    monkeypatch.setitem(sys.modules, "flyx_convert", ModuleType("flyx_convert"))
    monkeypatch.setitem(
        sys.modules, "flyx_convert.convert", SimpleNamespace(SafeTensors=Weights, convert=convert)
    )
    path = tmp_path / "converted"
    with pytest.raises(RuntimeError, match="failed conversion"):
        flyx.export(tmp_path, path)
    assert Weights().names() == [*scales(), "q.weight"]
    path.touch()
    with pytest.raises(FileExistsError):
        flyx.export(tmp_path, path)


def test_flyx_rejects_process_overrides(monkeypatch):
    monkeypatch.setenv("FLYX_DRAFT_TREE", "0")
    with pytest.raises(ValueError, match="overrides"):
        flyx.run(None)

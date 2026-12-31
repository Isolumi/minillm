"""Loading prepacked verifier weights without quantizing the checkpoint twice."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from benchmarks.nvfp4 import calibration, matrix


def test_fp8_scale_recovers_every_positive_finite_fp16_peak():
    peaks = torch.arange(1, 0x7C00, dtype=torch.int16).view(torch.float16)
    scales = peaks.float().clamp_min(1e-8) / 448
    assert torch.equal(matrix.original_peak(scales), peaks)
    with pytest.raises(ValueError):
        matrix.original_peak(scales.half())


def make_files(work):
    directory = work / "calibration"
    directory.mkdir()
    checksums = []
    for i in range(3):
        path = directory / f"{i}.safetensors"
        data = {}
        for name in calibration.NAMES:
            data[name + ".bits"] = torch.full((2,), i + 1, dtype=torch.uint8)
            data[name + ".scales"] = torch.full((1,), i + 2, dtype=torch.uint8)
            data[name + ".global"] = torch.tensor(1.0)
        save_file(data, path)
        checksums.append(hashlib.sha256(path.read_bytes()).hexdigest())
    manifest = {
        "samples": calibration.OUTPUT_SHA,
        "revision": calibration.REQUEST["revision"],
        "layers": checksums,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def empty_blocks():
    def blank():
        return SimpleNamespace(
            weight_scale=1.0,
            activation_scale=3.0,
            w=(torch.zeros(2, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)),
        )

    return [SimpleNamespace(**{name: blank() for name in calibration.NAMES}) for _ in range(3)]


def test_load_checks_ranges_and_uses_per_projection_packing(tmp_path):
    make_files(tmp_path)
    blocks = empty_blocks()
    calibration.load_calibration(tmp_path, blocks)
    for i, b in enumerate(blocks):
        for name in calibration.NAMES:
            p = getattr(b, name)
            assert p.activation_scale == 12.0 and p.adaptive == (name in ("gate_up", "down"))
            assert p.w[0].tolist() == [i + 1, i + 1]
            assert p.w[1].item() == i + 2
    blocks[1].out.weight_scale = 4
    with pytest.raises(ValueError, match="weight range"):
        calibration.load_calibration(tmp_path, blocks)
    with pytest.raises(ValueError, match="layer count"):
        calibration.load_calibration(tmp_path, blocks[:-1])


def test_parallel_checks_finish_before_copying_any_calibration(tmp_path):
    directory = make_files(tmp_path)
    (directory / "2.safetensors").write_bytes(b"bad")
    blocks = empty_blocks()
    with pytest.raises(ValueError, match="2.safetensors"):
        calibration.load_calibration(tmp_path, blocks)
    assert blocks[0].qkv.w[0].tolist() == [0, 0]


def test_calibration_buffers_skip_initial_quantization():
    if not torch.cuda.is_available():
        pytest.skip("CUDA activation buffers")
    from benchmarks.forktree.engine import Linear

    w = torch.full((4096, 4096), 0.125, dtype=torch.float16, device="cuda")
    data = Linear.pack(w, torch.tensor(0.25, device=w.device))
    lib = SimpleNamespace(project=object())
    dst = matrix.Matrix._calibration_buffer(lib, data)
    assert dst.weight_scale == 0.125 / (448 * 6)
    assert dst.activation_scale == 0.25 / 6
    assert dst.rows == dst.padded == 32
    assert dst.w[0].numel() == w.numel() // 2
    assert dst.x[0].numel() == 32 * 4096 // 2


def test_reading_calibration_on_cpu_leaves_gpu_buffers_for_the_main_thread(tmp_path):
    make_files(tmp_path)
    layers = calibration.read_calibration(tmp_path, 3)
    assert len(layers) == 3
    assert all(t.device.type == "cpu" for layer in layers for t in layer.values())
    blocks = empty_blocks()
    calibration.apply_calibration(layers, blocks)
    for i, block in enumerate(blocks):
        assert (block.gate_up.w[0] == i + 1).all()
        assert block.down.activation_scale == 12.0


def test_verify_draft_before_mapping_weights(tmp_path, monkeypatch):
    from benchmarks.nvfp4 import spine

    path = tmp_path / "spine"
    path.mkdir()
    cfg = {"draft_block_causal": True}
    (path / "config.json").write_text(json.dumps({"dflash_config": cfg}))
    weights = path / "model.safetensors"
    save_file({"weight": torch.ones(1)}, weights)
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.iterdir()}
    monkeypatch.setattr(spine, "HASHES", hashes)
    loaded, tensors = spine.read_backbone(tmp_path)
    assert loaded == cfg and torch.equal(tensors["weight"], torch.ones(1))
    del tensors
    weights.write_bytes(b"bad checkpoint")
    with pytest.raises(ValueError, match="Unexpected file contents"):
        spine.read_backbone(tmp_path)


@pytest.mark.parametrize("kind", ["three", "dual", "fixed"])
def test_verify_both_mlp_projections_in_all_layers(tmp_path, kind):
    from benchmarks.nvfp4.diagnostics import three

    table = three.Table(kind)
    path = three.directory(tmp_path, table)
    path.mkdir()
    manifest = {
        "samples": calibration.OUTPUT_SHA,
        "revision": calibration.REQUEST["revision"],
        "dual": kind == "dual",
        "fixed": kind == "fixed",
        "files": {},
    }
    for i in range(2):
        for projection in ("gate_up", "down"):
            file = path / f"{i}.{projection}.safetensors"
            file.write_bytes(file.name.encode())
            manifest["files"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))
    files = three.checked_files(tmp_path, 2, table=table)
    assert files[1]["down"] == path / "1.down.safetensors"
    files[1]["down"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="1.down.safetensors"):
        three.checked_files(tmp_path, 2, table=table)


def test_streaming_loader_groups_shards_by_layer_and_assigns_kv_planes(tmp_path, monkeypatch):
    from benchmarks.nvfp4 import runtime

    monkeypatch.setattr(runtime, "HERE", tmp_path)
    monkeypatch.setattr(runtime, "get_norm", lambda kind: kind)
    (tmp_path / "scales.json").write_text("[[1, 2, 3, 4], [5, 6, 7, 8]]")
    config = {"eos_token_id": [151645, 151643]}
    (tmp_path / "generation_config.json").write_text(json.dumps(config))
    shards = [
        {"model.layers.1.a": 4, "model.layers.0.b": 2, "lm_head.weight": 7},
        {
            "model.layers.0.a": 1,
            "model.layers.1.b": 5,
            "model.embed_tokens.weight": 3,
            "model.norm.weight": 6,
        },
    ]
    files = {}
    for i, values in enumerate(shards):
        path = tmp_path / f"{i}.safetensors"
        save_file({k: torch.tensor([v], dtype=torch.bfloat16) for k, v in values.items()}, path)
        files.update({k: path.name for k in values})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))

    seen = []

    def pack(layer, kv, scales):
        assert set(layer) == {"a", "b"}
        assert all(t.dtype == torch.float16 for t in layer.values())
        seen.append((layer["a"].item(), layer["b"].item(), kv.tolist(), scales.tolist()))
        return len(seen)

    monkeypatch.setattr(runtime.Layer, "pack", pack)
    p = object.__new__(runtime._Target)
    p.model, p.cache = tmp_path, torch.arange(4)
    p._load_target()
    assert seen == [(1, 2, [0, 1], [1, 2, 3, 4]), (4, 5, [2, 3], [5, 6, 7, 8])]
    assert p.layers == [1, 2]
    assert p.normalize == "triton" and p.eos == (151643, 151645)
    assert [t.item() for t in (p.embedding, p.norm, p.head)] == [3, 6, 7]
    assert all(t.dtype == torch.float16 for t in (p.embedding, p.norm, p.head))
    (tmp_path / "generation_config.json").write_text('{"eos_token_id":[0,1]}')
    with pytest.raises(ValueError, match="stop tokens"):
        p._load_target()

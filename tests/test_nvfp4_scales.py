"""The compressed scale representation is exact for the refitted model."""

import copy
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.nvfp4.calibration import fit
from benchmarks.nvfp4.diagnostics.scales import (
    codebook,
    native,
    pack,
    use_table,
    validate,
)
from benchmarks.nvfp4.matrix import Matrix, library

VALUES = [51, 54, 59, 63, 65, 68, 71, 74, 80, 82, 83, 86, 88, 89, 91, 94]


def test_fit_discrete_scales():
    # Include the maximum code, which carries a small prior in the fitter.
    values = VALUES[:-1] + [126]
    data = np.repeat(np.array(values, dtype=np.uint8), np.arange(1, 17) * 16)
    assert codebook(data) == (values, 0.0)
    rng = np.random.default_rng(5090)
    x = rng.integers(2, 127, size=(8, 8, 64), dtype=np.uint8)
    table, error = codebook(x)
    expected = np.abs(x[..., None].astype(np.int32) - np.array(table)).min(-1)
    assert error == pytest.approx((expected**2).mean())
    assert codebook(x.ravel()[::-1]) == (table, error)


@pytest.mark.parametrize("bad", [0, 127, 128, 255])
def test_bad_scale_codes(bad):
    with pytest.raises(ValueError, match="E4M3"):
        codebook(np.array([bad], dtype=np.uint8))
    with pytest.raises(ValueError, match="16 increasing"):
        validate([bad] + VALUES[1:])
    with pytest.raises(ValueError, match="Unrepresentable"):
        pack(torch.full((2, 1, 64), bad, dtype=torch.uint8), VALUES)


def test_mma_fragments_are_nibble_pairs():
    table = torch.tensor(VALUES, dtype=torch.uint8)
    ids = torch.arange(128).reshape(2, 1, 64) % 16
    storage = pack(table[ids], VALUES)
    assert storage.shape == (2, 1, 32) and storage.is_contiguous()
    restored = torch.stack((storage & 15, storage >> 4), -1).reshape(2, 1, 8, 4, 2)
    assert torch.equal(restored.transpose(-1, -2).reshape_as(ids), ids)
    assert validate(VALUES)[1] == int.from_bytes(bytes(VALUES[4:8]), "little")
    with pytest.raises(ValueError, match="16 increasing"):
        validate(VALUES[:8] * 2)
    with pytest.raises(ValueError, match="64 scale"):
        pack(table[ids][:, :, :32], VALUES)


@pytest.fixture(scope="module")
def gpu():
    work = Path(os.environ.get("MINILLM_NVFP4_WORK", "."))
    if not (work / "levels.so").is_file() or not torch.cuda.is_available():
        pytest.skip("Build levels.so and set MINILLM_NVFP4_WORK")
    return library(work), native(work)


@torch.inference_mode()
def test_fit_uses_only_permitted_levels(gpu):
    _, lib = gpu
    torch.manual_seed(5090)
    solver = SimpleNamespace(feedback=partial(lib.levels_fit, *validate(VALUES)))
    x = torch.randn((1024, 256), device="cuda", dtype=torch.float16)
    w = torch.randn((64, 256), device="cuda", dtype=torch.float16)
    _, scales, _ = fit(solver, x, w)
    assert set(scales.cpu().flatten().tolist()) <= set(VALUES)


@torch.inference_mode()
@pytest.mark.parametrize("selection", [("gate_up",), ("down",), ("gate_up", "down")])
def test_mlp_bitwise_after_scale_packing(gpu, selection):
    regular, lib = gpu
    torch.manual_seed(5090)

    def fp(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16)

    def matrix(n, k):
        t = Matrix(regular, fp(n, k), 32, 20)
        t.adaptive = True
        codes = torch.tensor(VALUES, device="cuda", dtype=torch.uint8)
        t.w[1].copy_(codes[torch.randint(16, t.w[1].shape, device="cuda")])
        return t.streamed(parallel=n == 4096)

    gate = matrix(24576, 4096)
    down = matrix(4096, 12288)
    a, b = copy.copy(gate), copy.copy(down)
    for name, m in (("gate_up", a), ("down", b)):
        if name in selection:
            use_table(m, name, lib, VALUES)
    x, norm, residual = fp(1, 32, 4096), fp(4096), fp(1, 32, 4096)
    expected, res = gate.mlp(x, norm, residual, down)
    hidden = [v.clone() for v in down.x]
    actual, new_res = a.mlp(x, norm, residual, b)
    assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
    assert torch.equal(new_res, res)
    assert all(torch.equal(u, v) for u, v in zip(hidden, b.x, strict=True))

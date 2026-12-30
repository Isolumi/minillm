"""Operator checks for the fixed 32-row DSpine bridge on SM120."""

import os
from pathlib import Path

import pytest
import torch

from benchmarks.nvfp4 import spine
from benchmarks.nvfp4.matrix import library

BF = torch.bfloat16
E4 = torch.float8_e4m3fn


def test_fusion_only_affects_the_draft():
    from benchmarks.nvfp4.benchmark import POLICIES

    assert POLICIES["sender4"] == dict(POLICIES["staged_draft4"], fused_messages=True)
    with pytest.raises(ValueError, match="FP8"):
        spine.Draft.__new__(spine.Draft).fuse_messages(None)


def test_e4m3_fragments_preserve_each_weight():
    w = torch.arange(16 * 96).to(torch.uint8).view(16, 96).view(E4)
    packed, factor = spine._fragments(w, 4)
    assert packed.is_contiguous() and factor == 4
    assert packed.shape == (2, 3, 8, 4, 2, 4)
    # Lane 19 loads output 4 of the second group, with K offsets 12 and 28.
    assert torch.equal(packed[1, 2, 4, 3, 0], w.view(torch.uint8)[12, 76:80])
    assert torch.equal(packed[1, 2, 4, 3, 1], w.view(torch.uint8)[12, 92:96])
    assert torch.equal(packed.transpose(3, 4).transpose(1, 2).reshape_as(w), w.view(torch.uint8))


@pytest.fixture(scope="module")
def lib():
    path = os.environ.get("MINILLM_NVFP4_WORK")
    if not path or not torch.cuda.is_available():
        pytest.skip("needs the native SM120 library")
    return library(Path(path))


def test_scaled_code_keeps_root_lookup_and_bf16_rounding(lib):
    torch.manual_seed(5090)
    codes = torch.randn((32, 1024), device="cuda", dtype=BF)
    book = torch.nn.functional.normalize(torch.randn(8, 1024, device="cuda")).to(BF)
    root = torch.tensor([7], device="cuda")
    dest = torch.empty_like(codes, dtype=E4)
    spine._code[(32,)](codes, book, root, dest, num_warps=4)
    spine._code[(32,)](codes, book, root, num_warps=4)
    assert torch.equal(dest.view(torch.uint8), (codes * 8).to(E4).view(torch.uint8))
    assert torch.equal(codes[0], book[7] * 32)


@pytest.mark.parametrize("final", [False, True])
def test_send_and_write_match_position_and_predecessor(lib, final):
    torch.manual_seed(5090)
    weight = (torch.randn((1536, 1024), device="cuda") / 32).to(BF)
    write = spine._pack_bridge(torch.randn(4096, 512, device="cuda") / 24, 1.0)
    bias = torch.randn(512, device="cuda", dtype=BF)
    op = spine.Sender(lib, weight, bias, [write] * 5)
    codes = (torch.randn(32, 1024, device="cuda") * 8).to(E4)
    msg = torch.empty((32, 512), device="cuda", dtype=E4)
    query = torch.empty((31, 512), device="cuda") if final else None
    state = torch.randn((32, 4096), device="cuda", dtype=BF)
    before = state.clone()
    rms = torch.rand(32, device="cuda")
    op.project(codes, msg, query)
    op.write(4 if final else 0, msg, rms, state)

    def relative(a, b):
        return (a.float() - b.float()).norm() / b.float().norm()

    w, scale = spine._pack_bridge(weight, 8.0)
    projected = (codes.float() @ w.float().T * scale).to(BF).float()
    q, k, v = projected.chunk(3, dim=-1)
    u = q[1:] + bias.float()
    if final:
        assert relative(query, u) < 0.006
    expected = (torch.sigmoid(u + k[:-1]) * v[:-1]).to(E4)
    assert not torch.count_nonzero(msg[0].view(torch.uint8))
    # The split-K MMA reduction can move borderline values across a rounding boundary.
    assert relative(msg.float()[1:], expected) < 0.012
    delta = (msg.float() @ write[0].float().T * write[1]).to(BF)
    assert relative(state, before.float() + rms[:, None] * delta.float()) < 0.006
    assert torch.equal(state[0], before[0])
    with pytest.raises(ValueError, match="shape"):
        op.project(codes[:31], msg, query)
    with pytest.raises(ValueError, match="dtype"):
        op.write(0, msg, rms.to(BF), state)

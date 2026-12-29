import pytest
import torch

from guide.rmsnorm import SHAPES
from minillm.attention import project
from minillm.layers import get_norm, norm
from minillm.model import select_rmsnorm

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_automatic_backend_and_overrides(monkeypatch):
    monkeypatch.delenv("MINILLM_RMSNORM", raising=False)
    device = torch.device("cuda")
    assert select_rmsnorm(torch.device("cpu")) == "eager"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert select_rmsnorm(device) == "eager"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    assert select_rmsnorm(device) == "triton"
    monkeypatch.setenv("MINILLM_RMSNORM", "eager")
    assert select_rmsnorm(device) == "eager"
    assert select_rmsnorm(device, "triton") == "triton"


def test_eager_rounds_before_scaling():
    x = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float16)
    w = torch.tensor([1., 1.3, 1.5, -0.7], dtype=x.dtype)
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    assert not torch.equal(y.half() * w, (y * w).half())
    assert torch.equal(get_norm("eager")(x, w), y.half() * w)
    with pytest.raises(ValueError, match="Unknown RMSNorm"):
        get_norm("typo")


def test_attention_normalizes_q_and_k_only():
    weights = {f"{p}_proj.weight": torch.ones(128, 1) for p in "qkv"}
    weights.update({"q_norm.weight": torch.full((128,), 2.),
                    "k_norm.weight": torch.full((128,), 3.)})
    q, k, v = project(torch.ones(1, 4, 1), weights, lambda x, w: x * w)
    assert torch.all(q == 2) and torch.all(k == 3) and torch.all(v == 1)


@cuda
@pytest.mark.parametrize("shape", [*SHAPES.values(), (1, 3, 4096), (1, 7, 4096),
                                   (1, 9, 4096), (1, 20, 4096), (1, 3, 3, 128)])
def test_triton_matches_eager(shape):
    rng = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(shape, generator=rng, device="cuda", dtype=torch.float16)
    w = torch.randn(shape[-1], generator=rng, device="cuda", dtype=x.dtype)
    fn = get_norm("triton")
    torch.testing.assert_close(fn(x, w), norm(x, w), atol=0, rtol=0)
    rows = x.view(-1, shape[-1])
    rows[::3].zero_()
    rows[1::3].mul_(1e-5)
    rows[2::3].mul_(10000)
    torch.testing.assert_close(fn(x, w), norm(x, w), atol=0, rtol=0)


@cuda
def test_triton_input_contract():
    fn = get_norm("triton")
    x = torch.ones(8, 128, device="cuda", dtype=torch.float16)
    w = x[0]
    assert fn(x[:0], w).shape == (0, 128)
    for args in [(x.cpu(), w), (x.float(), w), (x, w[:-1]), (x[::2], w), (x, w.float())]:
        with pytest.raises(ValueError):
            fn(*args)

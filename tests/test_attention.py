import torch

from minillm.attention import angles, rotate, sdpa, reference_attention
from minillm.layers import norm


def test_split_half_rotation_keeps_the_norm():
    x = torch.randn(1, 21, 2, 128)
    actual = rotate(x, angles(torch.arange(21), x.dtype))
    torch.testing.assert_close(actual[:, 0], x[:, 0])
    torch.testing.assert_close(actual.norm(dim=-1), x.norm(dim=-1))


def test_qwen_gqa_prefill_and_decode_with_absolute_positions():
    torch.manual_seed(7)
    q = torch.randn(1, 5, 32, 128)
    k = torch.randn(1, 5, 8, 128)
    v = torch.randn_like(k)
    positions = torch.arange(5)
    expected = reference_attention(q, k, v, positions, positions)
    torch.testing.assert_close(sdpa(q, k, v, causal=True), expected)
    torch.testing.assert_close(sdpa(q[:, -1:], k, v), expected[:, -1:])


def test_rmsnorm():
    x = torch.randn(2, 4096)
    scale = torch.randn(4096)
    expected = torch.nn.functional.rms_norm(x, (4096,), scale, eps=1e-6)
    torch.testing.assert_close(norm(x, scale), expected)

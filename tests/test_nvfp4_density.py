import torch

from benchmarks.nvfp4.diagnostics.density import energy, entropy, groups, weight_summary
from benchmarks.nvfp4.diagnostics.layout import mma_tiles


def test_exact_zeros_cover_both_signs_and_the_whole_quartet():
    # Half the quartets contain +0, -0, +1, +1. The rest have four nonzeros.
    bits = torch.full((16, 32), 0x22, dtype=torch.uint8)
    bits[:, ::4] = 0x80
    factors = torch.full((16, 4), 2.0).to(torch.float8_e4m3fn)
    paired = mma_tiles(bits, factors)
    info = weight_summary([paired])
    assert info["two_or_fewer_nonzero_per_four"] == 0.5
    assert info["zero_weight_fraction"] == 0.25
    assert entropy(torch.tensor([1, 0, 1])) == 1.0
    actual = energy(*paired).view(16, -1, 8)
    assert actual[:, :, :2].eq(0).all()
    assert actual[:, :, 2:].eq(4).all()


def test_group_budget_charges_for_every_position_sharing_a_weight():
    root = torch.tensor([[0, 0, 0, 1000.0]])
    second = torch.tensor([[0, 1, 100, 0.0]])
    assert groups(root, 2)["exact_zero"].item() == 0.5
    assert groups(root + second, 2)["exact_zero"].item() == 0.0
    assert groups(root + second, 2)["within_1pct_squared_norm"].item() == 0.5
    assert groups(root + second, 1)["exact_zero"].item() == 0.25

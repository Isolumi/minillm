import pytest
import torch

from benchmarks.nvfp4.diagnostics import three


def test_three_bit_codes_eight_levels_all_pairs_and_lanes():
    # Positive zero, ±0.5, ±1, ±1.5 and -2 use these eight E2M1 codes.
    codes = torch.tensor([0, 1, 2, 3, 9, 10, 11, 12], dtype=torch.uint8)
    pairs = ((codes[:, None] << 4) | codes).flatten()
    order = torch.randperm(4096, generator=torch.Generator().manual_seed(5090))
    x = pairs.repeat(64)[order].view(4, 2, 512)
    packed = three.pack(x)
    assert packed.is_contiguous() and packed.shape == (4, 192, 4)
    assert 4 * packed.nbytes == 3 * x.nbytes
    assert torch.equal(three.unpack(packed), x)
    # Independent check of the CUDA load order. Each lane loads four
    # words, then two words. Each fourth word is distributed across them.
    for tile in range(4):
        for half in (0, 1):
            for lane in (0, 1, 15, 31):
                i = lane * 4 + half * 2
                a, b, c, d = x[tile, half].view(32, 4, 4)[lane]
                assert torch.equal(packed[tile, i], (a & 0xBB) | ((d & 0x11) << 2))
                assert torch.equal(packed[tile, i + 1], (b & 0xBB) | ((d & 0x22) << 1))
                assert torch.equal(
                    packed[tile, 128 + lane * 2 + half], (c & 0xBB) | ((d & 0x88) >> 1)
                )


@pytest.mark.parametrize("code", [4, 5, 6, 7, 8, 13, 14, 15])
def test_three_bit_pack_rejects_every_unsupported_nibble(code):
    for position in (0, 4, 8, 12):
        for shift in (0, 4):
            bits = torch.zeros((1, 2, 512), dtype=torch.uint8)
            bits[0, 1, position] = code << shift
            with pytest.raises(ValueError, match="eight"):
                three.pack(bits)


def test_three_bit_projection_pairs_match_storage():
    # Use one byte per tile as a marker to avoid large CPU random tensors.
    for name, n, k in [("gate_up", 1536, 64), ("down", 256, 192)]:
        x = torch.zeros((n, k, 512), dtype=torch.uint8)
        x[:, :, 0] = torch.arange(n)[:, None] // 8
        x[:, :, 1] = torch.arange(k)
        y = three.pair_tiles(x, name, striped=False)
        for col, tile in ((0, 0), (13, 17), (n // 2 - 1, k - 1)):
            i = col * k + tile
            rows = [col, col + n // 2] if name == "gate_up" else [2 * col, 2 * col + 1]
            assert torch.equal(y[i], x[rows, tile])
        if name == "down":
            from benchmarks.nvfp4.matrix import stripe_down

            scales = torch.zeros(128 * 192, 24, 4, dtype=torch.uint8)
            striped, _ = stripe_down(x, scales)
            any_pair = three.pair_tiles(striped, name, striped=True)
            for col, tile in ((1, 10), (36, 17), (127, 190)):
                src = ((tile // 16) * 128 + col) * 16 + tile % 16
                assert torch.equal(any_pair[src], y[col * k + tile])


def test_three_bit_projection_plans_spend_the_recorded_budget():
    for plan, budget in zip(three.PLANS.values(), [0, 12, 36, 90, 108], strict=True):
        gate, down = plan
        assert (gate | down) <= set(range(36))
        assert 2 * len(gate) + len(down) == budget

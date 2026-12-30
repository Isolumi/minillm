import hashlib
import json

import numpy as np
import pytest

from benchmarks.nvfp4.diagnostics import entropy


def pack(rows):
    """Write consecutive half-groups as feedback.cu would, without its lookup tables."""
    tiles = np.empty((len(rows), 1, 512), dtype=np.uint8)
    for i, tile in enumerate(rows):
        for r, codes in enumerate(tile):
            for j, code in enumerate(codes):
                group = j // 16
                base = (r % 8) * 16 + (group % 2) * 8 + r // 8 + (group // 2) * 2
                offset = (base + (j % 16 // 8) * 4) * 8 + j % 8
                if offset % 2 == 0:
                    tiles[i, 0, offset // 2] = code
                else:
                    tiles[i, 0, offset // 2] |= int(code) << 4
    return tiles


def test_recover_groups_including_sign_bits_and_both_zeros():
    raw = np.random.default_rng(5090).integers(0, 16, (3, 16, 64), dtype=np.uint8)
    bits = pack(raw)
    mag = entropy.masks(bits, entropy.MAGNITUDES)
    signed = entropy.masks(bits, entropy.SIGNED)
    for i, tile in enumerate(raw):
        for r, row in enumerate(tile):
            for j, group in enumerate(row.reshape(4, 16)):
                loc = (r % 8) * 8 + j % 2 * 4 + (j // 2) * 2 + r // 8
                assert mag[i, loc] == sum(1 << int(c) for c in set(group % 8))
                assert signed[i, loc] == sum(
                    1 << int(c) for c in set(np.where(group == 8, 0, group))
                )


def test_zero_canonicalization_and_pair_costs():
    # Each byte pairs a positive zero with a negative zero.
    one = entropy.costs(np.full((1, 1, 512), 0x80, dtype=np.uint8))
    assert one["entropy_raw"] == 1
    assert one["entropy"] == one["pairs"] == 0
    assert one["fits123m4"] == one["mag4"] == one["sy8"] == 1
    assert one["fits1467"] == 0
    two = entropy.costs(np.full((1, 1, 512), 0xFE, dtype=np.uint8))
    assert two["entropy"] == 1 and two["pairs"] == 0
    assert two["fits1467"] == 1 and two["fits123m4"] == 0
    # Cover all 225 numerical pairs uniformly, then repeat one of them.
    data = [i * 16 + j for i in range(16) if i != 8 for j in range(16) if j != 8]
    data += data + [0] * 62
    three = entropy.costs(np.array(data, np.uint8).reshape(1, 1, 512))
    assert three["pair_outside_128"] == (225 - 128) * 2 / 512
    assert three["tile_sy8"] == three["tile_mag4"] == 0


def test_shared_table_vs_separate_group_tables_and_projection_weighting():
    rows = np.tile(np.arange(16, dtype=np.uint8)[:, None], (1, 64))
    single = entropy.costs(pack([rows]))
    assert single["mag4"] == single["sy8"] == 1
    assert single["tile_mag4"] == single["tile_sy8"] == 0
    mixed = entropy.costs(pack([rows.T.reshape(16, 64)] * 2))
    assert mixed["mag4"] == mixed["sy8"] == 0
    result = entropy.combine([single, mixed])
    assert result["weights"] == 3072
    assert result["sy8"] == pytest.approx(1 / 3)


def test_reject_bad_shapes_and_unverified_calibration(tmp_path):
    for data in (np.empty((1, 512), np.uint8), np.empty((1, 2, 512), np.int8)):
        with pytest.raises(ValueError, match="tiles"):
            entropy.costs(data)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"layers": []}))
    with pytest.raises(ValueError, match="36"):
        entropy.study(tmp_path)
    (tmp_path / "0.safetensors").write_bytes(b"test")
    path.write_text(json.dumps({"layers": [hashlib.sha256(b"").hexdigest()] * 36}))
    with pytest.raises(ValueError, match="Changed calibration"):
        entropy.study(tmp_path)

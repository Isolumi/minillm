import argparse
import copy
import json
from types import SimpleNamespace

import pytest
import torch

from benchmarks.forktree.data import digest
from benchmarks.nvfp4.diagnostics import three, three_profile, three_report


@pytest.mark.parametrize("fixed", [False, True])
def test_three_bit_comparison_keeps_prompt_cost_and_checks_paths_before_averaging(fixed):
    prompts = {g: [{"index": 7, "prompt": [2]}] for g in three.SUITES["mix"]}
    row = {
        "index": 7,
        "output_ids": [4, 5],
        "terminal_id": 151645,
        "total_ms": 6,
        "ttft_ms": 1,
        "block_lengths": [2],
        "lookup_rounds": [0],
    }
    first = {
        "environment": {
            "three_fit_sha": "fit",
            "three_sha": "kernel",
            "nvfp4_sha": "model",
            "dual_tables": not fixed,
            "fixed_table": fixed,
            "model_revision": "qwen",
        },
        "suite": "mix",
        "offset": 0,
        "policies": dict.fromkeys(three_report.BOTH),
        "groups": {
            g: {
                "input_sha": digest(batch),
                "limit": 512,
                "rows": {three.CONTROL: [row], "all": [dict(row, total_ms=2)]},
            }
            for g, batch in prompts.items()
        },
    }
    ref = copy.deepcopy(first)
    second = copy.deepcopy(first)
    second["offset"] = 1
    for g in prompts:
        ref["groups"][g]["rows"] = {"reference": [row]}
        second["groups"][g]["rows"]["all"][0]["total_ms"] = 4
    data = three_report.collect([first, second], ref, prompts)
    grades = {k: {g: [1] for g in prompts} for k in data}
    score = three_report.compare(data, grades, list(prompts), timed=True)
    assert score["relative"]["speedup"] == 2
    assert score["all"]["agreement"]["identical_replies_and_stops"] == 2
    assert "relative" not in three_report.compare(data, grades, list(prompts), timed=False)
    with pytest.raises(ValueError, match="opposite offsets"):
        three_report.collect([first, first], ref, prompts)
    second["environment"].update(dual_tables=fixed, fixed_table=not fixed)
    with pytest.raises(ValueError, match="same three-bit fit"):
        three_report.collect([first, second], ref, prompts)
    second["environment"].update(dual_tables=not fixed, fixed_table=fixed)
    second["environment"]["three_fit_sha"] = "refit"
    with pytest.raises(ValueError, match="same three-bit fit"):
        three_report.collect([first, second], ref, prompts)
    second["environment"]["three_fit_sha"] = "fit"
    second["groups"]["math"]["rows"]["all"][0].update(block_lengths=[1, 1], lookup_rounds=[0, 0])
    with pytest.raises(ValueError, match="Accepted path"):
        three_report.collect([first, second], ref, prompts)


@pytest.mark.parametrize("suite", ["dev", "mix", "reserve", "fresh"])
@pytest.mark.parametrize("table", list(three.Table))
def test_replay_uses_the_recorded_suite_and_fit(tmp_path, suite, table):
    fit = three.directory(tmp_path, table) / "manifest.json"
    fit.parent.mkdir()
    fit.write_text("fit")
    native = tmp_path / "three.so"
    native.write_bytes(b"kernel")
    trial = tmp_path / "trial.json"
    data = {
        "suite": suite,
        "groups": {group: {} for group in three.SUITES[suite]},
        "environment": {
            "three_fit_sha": three.sha(fit),
            "three_sha": three.sha(native),
            "dual_tables": table is three.Table.DUAL,
            "fixed_table": table is three.Table.FIXED,
        },
    }
    trial.write_text(json.dumps(data))
    assert three.read_trial(trial, tmp_path, table) == data
    for other in set(three.Table) - {table}:
        with pytest.raises(ValueError, match="same three-bit"):
            three.read_trial(trial, tmp_path, other)
    trial.write_text(json.dumps({**data, "groups": {}}))
    with pytest.raises(ValueError, match="Incomplete"):
        three.read_trial(trial, tmp_path, table)
    trial.write_text(json.dumps(data))
    native.write_bytes(b"changed")
    with pytest.raises(ValueError, match="same three-bit"):
        three.read_trial(trial, tmp_path, table)


def test_three_bit_table_selection_is_unambiguous():
    cli = argparse.ArgumentParser()
    three.add_table_options(cli)
    assert three.server_name(cli.parse_args([]).table) == "nvfp4"
    assert three.server_name(cli.parse_args(["--fixed"]).table) == "fixed3"
    assert three.server_name(cli.parse_args(["--dual"]).table) == "dual3"
    with pytest.raises(SystemExit):
        cli.parse_args(["--dual", "--fixed"])
    with pytest.raises(ValueError, match="supported"):
        three.server_name(three.Table.NARROW)


@pytest.mark.parametrize("suite,plans", [("mix", ["kl12"]), ("reserve", ["all"])])
def test_three_bit_profile_requires_timed_full_mlp_and_matching_suite(
    tmp_path, monkeypatch, suite, plans
):
    trial = {"suite": suite, "policies": dict.fromkeys(plans)}
    monkeypatch.setattr(three, "read_trial", lambda *_: trial)
    args = SimpleNamespace(
        out=tmp_path / "profile.json",
        local=False,
        work=tmp_path,
        trial=None,
        table=three.Table.FIXED,
    )
    with pytest.raises(ValueError, match="all-layer plan"):
        three_profile.run(args)
    assert not args.out.exists()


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


def test_alternate_tables_follow_the_scale_bytes_in_each_operand():
    # Construct the CUDA calibration layout independently, one group at a time.
    rng = torch.Generator().manual_seed(5090)
    flags = torch.randint(2, (8, 64), generator=rng, dtype=torch.uint8)
    tables = ((flags << 7) | 63).view(4, 2, 64)
    codes = torch.tensor([[1, 4, 6, 7], [1, 3, 5, 7]], dtype=torch.uint8)
    bits = torch.empty((8, 128, 4), dtype=torch.uint8)
    for tile in range(8):
        for row in range(16):
            for group in range(4):
                scale = row % 8 * 8 + row // 8 * 4 + group
                offset = row % 8 * 16 + group % 2 * 8 + row // 8 + group // 2 * 2
                magnitudes = codes[int(flags[tile, scale])]
                signed = torch.cat((magnitudes, magnitudes | 8))
                bits[tile, offset] = signed[::2] | (signed[1::2] << 4)
                bits[tile, offset + 4] = signed[1::2] | (signed[::2] << 4)
    tiles = bits.view(4, 2, 512)
    packed = three.pack(tiles, tables=tables)
    assert 4 * packed.nbytes == 3 * tiles.nbytes
    assert torch.equal(three.unpack(packed, tables=tables), tiles)
    tables[0, 0, 3] ^= 128
    with pytest.raises(ValueError, match="eight"):
        three.pack(tiles, tables=tables)
    with pytest.raises(ValueError, match="selector"):
        three.unpack(packed, tables=tables[:, :, :-1])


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


@pytest.mark.parametrize(("name", "grid", "tiles"), [("gate_up", 768, 64), ("down", 128, 192)])
@pytest.mark.parametrize("table", [three.Table.FIXED, three.Table.DUAL])
def test_stripes_follow_cuda_addresses(name, grid, tiles, table):
    # Mark each pair with its original index. Check the complete address space
    # independently of how the host code implements the transpose.
    original = torch.arange(grid * tiles).view(-1, 1)
    raw = torch.randint(256, (2 * grid, tiles, 64), dtype=torch.uint8)
    tables = three.pair_tiles(raw, name, False, size=64)
    weights, scales = three.striped_layout(original, tables, name, table)
    block = original // tiles
    z = original % tiles
    pair = ((z // 8) * grid + block) * 8 + z % 8
    assert weights.is_contiguous() and scales.is_contiguous()
    assert torch.equal(weights[pair.flatten()], original)
    if name == "gate_up" and table is three.Table.DUAL:
        assert scales.data_ptr() == raw.data_ptr()
        assert torch.equal(scales, raw)
    else:
        # Each of the eight lane groups loads a uint4, two uint2 per pair.
        rows = scales[pair.flatten()].view(-1, 8, 2, 8)
        for j in range(2):
            plane = raw[j * grid : (j + 1) * grid] if name == "gate_up" else raw[j::2]
            expected = plane.reshape(-1, 8, 8)
            assert torch.equal(rows[:, :, j], expected)

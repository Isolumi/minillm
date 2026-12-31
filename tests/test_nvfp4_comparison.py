import json
from types import SimpleNamespace

import pytest

from benchmarks.forktree.data import digest
from benchmarks.nvfp4.comparison import (
    edge,
    exl,
    paired,
    protocol,
    rival,
    rival_counts,
    stage,
)


def result(ids, elapsed=1, stop=151645):
    return {"index": 42, "output_ids": ids, "total_ms": elapsed, "terminal_id": stop}


def test_offline_scoring_never_exports_answers():
    item = {"index": 42, "prompt": [1, 2, 3], "expected": "42", "tag": "format"}
    data = stage.export({"dev_math": [item], "dev_instructions": [item]})
    assert data["pilot_math"] == data["dev_math"] == [{"index": 42, "prompt": [1, 2, 3]}]


def test_exl_keeps_actual_stop_and_requires_an_uncached_prompt():
    prompt = [5, 3]
    stop = exl.STOP[1]
    row = {
        "eos_reason": "stop_token",
        "eos_triggering_token_id": stop,
        "cached_tokens": 0,
        "new_tokens": 2,
    }
    ids = [*prompt, 4, stop]
    assert exl.completed(row, ids, prompt, 12) == ([4, stop], {"cached_tokens": 0})
    assert exl.completed(dict(row, eos_reason="max_new_tokens"), [*prompt, 4, 5], prompt, 2)[0] == [
        4,
        5,
    ]
    for change in [
        {"cached_tokens": 1},
        {"cached_pages": 1},
        {"new_tokens": 1},
        {"eos_triggering_token_id": exl.STOP[0]},
        {"eos_reason": "loop_detected"},
    ]:
        with pytest.raises(ValueError):
            exl.completed({**row, **change}, ids, prompt, 12)
    with pytest.raises(ValueError):
        exl.completed(row, ids, list(reversed(prompt)), 12)


@pytest.mark.parametrize(
    "kind,width,block,proposal",
    [("dspark", 64, 15, 15), ("dflash", 64, 16, 0), ("domino", 60, 60, 0), ("jetspec", 64, 128, 0)],
)
def test_edge_config_uses_the_built_draft_and_its_native_length(
    tmp_path, kind, width, block, proposal
):
    def write(role, spec):
        limits = {"max_spec_verify_tokens": width, "max_spec_draft_tokens": block}
        config = {"engine_role": role, "spec_decode_type": spec, "builder_config": limits}
        (tmp_path / f"{role}_config.json").write_text(json.dumps(config))

    write("base", kind)
    write("draft", kind)
    args = SimpleNamespace(engine=tmp_path, width=width, topk=4, proposal_tokens=None)
    assert edge.draft_settings(args) == (kind, proposal)
    prefix = "" if kind == "dspark" else kind + "_"
    assert edge.name_for(args) == f"edge_{prefix}{tmp_path.name}_{width}-4-{proposal}"
    args.proposal_tokens = 15
    assert edge.name_for(args).endswith("-4-15")
    args.proposal_tokens = block + 1
    with pytest.raises(ValueError, match="capacity"):
        edge.draft_settings(args)
    args.proposal_tokens = None
    args.width = width + 1
    with pytest.raises(ValueError, match="width"):
        edge.draft_settings(args)
    write("draft", "dspark" if kind != "dspark" else "domino")
    with pytest.raises(ValueError, match="matching"):
        edge.draft_settings(args)


def test_edge_replay_removes_warmup_and_counts_only_returned_decisions():
    cases = [{"index": 42, "prompt": [21, 22, 23]}]
    config = {"verify_tokens": 64}
    batch = {
        "input_sha": digest(cases),
        "configuration": config,
        "limit": 512,
        "prefix_reuse": False,
        "rows": [result([18, 12, 19])],
    }
    counters = SimpleNamespace(
        total_iterations=2,
        total_proposed_draft_tokens=30,
        total_accepted_draft_tokens=4,
        total_generated_tokens=6,
    )
    runtime = SimpleNamespace(get_spec_decode_generation_metrics=lambda: counters)

    def generate(prompt, limit):
        assert prompt == [21, 22, 23] and limit == 512
        counters.total_iterations += 1
        counters.total_proposed_draft_tokens += 15
        counters.total_accepted_draft_tokens += 2
        counters.total_generated_tokens += 3
        return [18, 12, 19, 151645], {}

    check = edge.replay(batch, cases, config, generate, runtime)
    assert check["decisions_per_pass"] == 3
    assert check["raw"] == {"passes": 1, "proposed": 15, "accepted": 2, "generated": 3}
    with pytest.raises(ValueError, match="configuration"):
        edge.replay(batch, cases, {}, generate, runtime)
    batch["rows"][0]["terminal_id"] = 151643
    with pytest.raises(ValueError, match="greedy reply"):
        edge.replay(batch, cases, config, generate, runtime)


def test_time_ratios_and_throughput_differ_with_output_lengths():
    # Three visible tokens in two ms vs two tokens in four ms. Stops are hidden.
    a, b = [result([1]), result([2, 3])], [result([1], 2), result([3], 2)]
    metrics = paired.relative([a[:1], a[1:]], [b[:1], b[1:]], marks=[(1, 1), (0, 1)])
    assert metrics["speedup"] == 3
    assert metrics["correct_per_second"]["candidate"] == 500
    assert metrics["correct_per_second"]["baseline"] == 500
    assert metrics["correct_per_second"]["ratio_95"] == [1, 1]
    assert metrics["both_correct"]["requests"] == 1
    assert metrics["both_correct"]["speedup"] == 2
    assert metrics["wall_time_ratio"] == 2
    assert metrics["speedup_95"] == [3, 3]
    assert paired.exact(a, b)["identical_replies_and_stops"] == 1
    assert paired.exact(a[:1], [result([1], stop=151643)])["identical_replies_and_stops"] == 0


def test_reference_decision_prefixes_count_early_stops_and_prior_mismatches():
    # Exactly seven visible tokens and one hidden stop count as eight decisions.
    seven = list(range(7))
    ref = [result(seven), result(seven), result(seven), result([1]), result([])]
    rows = [
        result(seven, stop=151643),
        result(seven[:6]),
        result([42, *seven[1:]]),
        result([1]),
        result([]),
    ]
    score = paired.exact(rows, ref)
    assert score["identical_replies_and_stops"] == 2
    assert score["differ_only_in_stop"] == 1
    assert score["decision_prefixes"] == {
        "1": {"reference_reaches": 5, "identical": 4},
        "8": {"reference_reaches": 3, "identical": 0},
        "32": {"reference_reaches": 0, "identical": 0},
        "128": {"reference_reaches": 0, "identical": 0},
    }
    with pytest.raises(ValueError):
        paired.exact(rows[:-1], ref)


def test_diagnostics_keep_all_requests_in_primary_estimate():
    rows = [result([0] * 12), result([3], stop=None), result([2])]
    report = paired.relative([rows], [rows])
    assert report["requests"] == 3
    assert report["neither_repeated"]["requests"] == 2
    assert report["both_stopped_without_repetition"]["requests"] == 1
    task = paired.grade([[0, 1, 1]], [[1, 0, 1]])
    assert task["gained"] == task["lost"] == 1
    assert task["percentage_points"] == 0


def test_averaging_checks_each_reply_and_stop():
    a = [[result([1], 4)], [result([1], 2)]]
    assert protocol.average(a) == [result([1], 3)]
    for alt in (result([1], stop=151643), result([2])):
        with pytest.raises(ValueError, match="output changed"):
            protocol.average([*a, [alt]])


def test_pass_budget_uses_visible_tokens_and_averages_ttft():
    # Three visible IDs and a stop. The first decision belongs to prefill.
    row = dict(
        result([1, 2, 3], 12),
        ttft_ms=4,
        block_lengths=[2, 1],
        lookup_rounds=[True, False],
    )
    rows = protocol.average([[row], [dict(row, ttft_ms=2, total_ms=10)]])
    budget = paired.decode_budget(rows, 500)
    assert budget["decisions_per_pass"] == 1.5
    assert budget["accepted_per_pass"] == 0.5
    assert budget["draft_pass_lengths"] == {1: 1}
    assert budget["nonfinal"] is None
    assert budget["accepted_per_draft_pass"] == 0
    assert budget["ttft_fraction"] == 3 / 11
    assert budget["tokens_s_without_ttft"] == 375
    assert budget["mean_ttft_ms"] == 3
    assert budget["pass_ms"] == 4
    assert budget["goal_pass_ms_at_current_acceptance"] == 1.5
    assert budget["goal_mean_ttft_ms_at_current_decode"] is None
    assert paired.decode_budget(rows, 300)["goal_mean_ttft_ms_at_current_decode"] == 2.0
    assert budget["goal_decisions_per_pass_at_current_time"] == 4
    assert paired.decode_budget(rows, 1000)["goal_pass_ms_at_current_acceptance"] is None
    assert paired.decode_budget([result([1])], 500) is None
    with pytest.raises(ValueError, match="path changed"):
        protocol.average([[row], [dict(row, block_lengths=[1, 2])]])


def test_early_misses_exclude_the_last_pass_of_each_reply_and_prompt_copies():
    rows = [
        {"block_lengths": [1, 2, 1], "lookup_rounds": [False, False, False]},
        {"block_lengths": [1, 4, 3], "lookup_rounds": [True, False, False]},
        {"block_lengths": [], "lookup_rounds": []},
    ]
    assert paired.early_misses(rows) == {
        "nonfinal_draft_passes": 3,
        "none_accepted": 1,
        "one_accepted": 1,
        "median_accepted": 1,
    }


def test_rival_counters_sum_scalar_labels_and_ignore_position_vectors():
    model = SimpleNamespace(
        get_metrics=lambda: [
            SimpleNamespace(name="vllm:spec_decode_num_drafts", value=8),
            SimpleNamespace(name="vllm:spec_decode_num_drafts", value=9),
            SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens", value=23),
            SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens_per_pos", values=[16, 7]),
            SimpleNamespace(name="vllm:some_other_counter", value=112),
        ]
    )
    assert rival_counts.counters(model) == {"drafts": 17, "accepted_tokens": 23}


def test_raw_ids_and_stops_match_between_protocols(tmp_path):
    prompts = [{"index": 42, "prompt": [1, 2]}]
    rows = rival.measure(prompts, 512, lambda p, n: ([3, 151645], {"cached_tokens": 0}))
    batch = {"input_sha": digest(prompts), "limit": 512}
    protocol.validate(batch, "math", prompts, rows)
    assert protocol.sequence(rows[0]) == [3, 151645]
    for changes in (
        {"cached_tokens": 1},
        {"terminal_id": None},
        {"total_ms": float("inf")},
        {"index": 1},
    ):
        with pytest.raises(ValueError):
            protocol.validate(batch, "math", prompts, [{**rows[0], **changes}])
    path = tmp_path / "trial.json"
    path.write_text(
        json.dumps(
            {
                "environment": {"model_revision": rival.REQUEST["revision"]},
                "policies": {"compact": {}},
                "groups": {"math": {**batch, "rows": {"compact": rows}}},
            }
        )
    )
    inputs = {"math": prompts}
    assert protocol.collect("compact", [path], inputs)[0] == {"math": rows}
    with pytest.raises(ValueError, match="duplicated"):
        protocol.collect("compact", [path, path], inputs)
    with pytest.raises(ValueError, match="input"):
        protocol.collect("compact", [path], {"math": [dict(prompts[0], prompt=[3])]})


def test_transfer_uses_only_complete_unique_first_turns_in_context():
    from benchmarks.nvfp4.comparison.transfer import select

    items = [
        {"category": "qa", "turns": [first, "unused"]}
        for first in [
            "a",
            "a",
            "... FULL BENCHMARK DATA ...",
            "b",
            "c" * 640,
            "d" * 641,
        ]
    ]
    rows, skipped = select(items, lambda x: list(x.encode()), {(ord("b"),)})
    assert skipped == {"duplicate": 2, "too_long": 1, "withheld": 1}
    assert [r["index"] for r in rows] == [0, 4]
    assert rows[0] == {"index": 0, "prompt": [97], "category": "qa"}
    assert len(rows[1]["prompt"]) == 640


@pytest.mark.parametrize(
    ("policy", "revision"),
    [
        ("v_xpress_4p_128c_split_fp8_noasync_head_nv4", rival.xpress.REVISION),
        ("v_ds_15_512_fp8_noasync", rival.DSREV),
        ("v_spine_16k16_separate", rival.SPINE_REV),
        ("v_dflash2_zeng_15_fp8", rival.DFLASH2["zeng"]["revision"]),
        ("v_dflash2_arbora_15_bf16", rival.DFLASH2["arbora"]["revision"]),
        ("v_eagle3_15", rival.EAGLE_REV),
        ("edge_quick64_64-8-15", rival.DSREV),
        ("edge_domino_60_60-4-0", edge.DRAFT_REVISIONS["domino"]),
        ("edge_dflash_64_64-8-0", edge.DRAFT_REVISIONS["dflash"]),
        ("edge_jetspec_64_64-8-0", edge.DRAFT_REVISIONS["jetspec"]),
    ],
)
def test_short_budget_checks_the_selected_draft_and_primary_settings(policy, revision):
    from benchmarks.nvfp4.comparison.limits import check_rival

    config = {
        "prefix_reuse" if policy.startswith("edge_") else "enable_prefix_caching": False,
        "input_tokenizer_revision": rival.REQUEST["revision"],
        "checkpoint_revision": rival.NVREV,
        "draft_revision": revision,
    }
    ext = {"policy": policy, "configuration": config}
    primary = {"engine": policy, "configuration": config.copy()}
    check_rival(ext, primary)
    primary["configuration"]["async_scheduling"] = True
    with pytest.raises(ValueError, match="full-length"):
        check_rival(ext, primary)
    with pytest.raises(ValueError, match="rival setup"):
        check_rival(dict(ext, policy="unknown"))
    config["draft_revision"] = rival.EAGLE_REV if revision == rival.DSREV else rival.DSREV
    with pytest.raises(ValueError, match="rival setup"):
        check_rival(ext)


def test_capped_speed_keeps_early_stops_and_reports_equal_length_subset():
    from benchmarks.nvfp4.comparison.limits import compare

    a = [[result([1, 2], 2, stop=None), result([3], 1)]]
    b = [[result([1, 2], 5, stop=None), result([3, 4], 2, stop=None)]]
    report = compare(a, b, 2)
    assert report["comparison"]["requests"] == 2
    assert report["both_at_limit"]["requests"] == 1
    assert report["both_at_limit"]["speedup"] == 2.5
    assert report["candidate"]["visible_tokens"] == 3


def test_monitor_separates_live_throttle_flags_from_memory_activity():
    from benchmarks.nvfp4.comparison.monitor import parse

    rows = [
        "65, 2540, 14000, 490, 575, 95, 78, 28000, Active, Not Active, Not Active",
        "67, 2500, 14000, 560, 575, 98, 81, 28000, Not Active, Not Active, Not Active",
    ]
    result = parse(rows)
    assert result["samples"] == 2
    assert result["power_cap_samples"] == 1
    assert result["hardware_thermal_samples"] == 0
    assert result["graphics_mhz"]["median"] == 2520
    assert result["memory_active_percent"]["min"] == 78
    with pytest.raises(ValueError):
        parse([rows[0].replace("Active", "N/A")])
    with pytest.raises(ValueError):
        parse(["65, 2500"])


def test_replay_uses_absolute_position_and_counts_only_drafted_passes():
    import torch

    from benchmarks.nvfp4.forced import decisions, summarize

    target = torch.tensor([0, 0, 0, 11, 12, 13, 14, 15])
    depths = torch.tensor([0, 1, 1, 2])
    chosen = decisions(target, torch.arange(3, 7), depths)
    assert chosen.tolist() == [12, 13, 13, 14]
    row = {
        "total_ms": 10.0,
        "ttft_ms": 2.0,
        "block_lengths": [5, 3],
        "lookup_rounds": [True, False],
        "terminal_id": 151645,
        "output_ids": list(range(8)),
    }
    result = summarize([row])
    assert result["decisions_per_pass"] == 4
    assert result["accepted_per_draft_pass"] == 2
    assert result["mean_pass_ms_with_override"] == 4


def test_rival_rejects_overrun_and_cached_tokens():
    prompts = [{"index": 42, "prompt": [1]}]
    for ids, cached in (([1, 2, *rival.STOP[:1]], 0), ([1, 2], 1)):
        with pytest.raises(ValueError):
            rival.measure(prompts, 2, lambda p, n, ids=ids, c=cached: (ids, {"cached_tokens": c}))


def test_shared_rival_protocol_keeps_warmup_outside_measurement(tmp_path):
    inputs = {
        "instructions": [{"index": 0, "prompt": [1]}],
        "math": [{"index": 3, "prompt": [2]}],
    }
    (tmp_path / "data.json").write_text(json.dumps(inputs))
    args = SimpleNamespace(path=tmp_path, out=tmp_path, groups=list(inputs))
    budgets = []

    def generate(prompt, limit):
        budgets.append(limit)
        return [3, rival.STOP[0]], {}

    rival.record(args, "engine", generate, {}, {})
    for group, rows in inputs.items():
        data = json.loads((tmp_path / f"engine.{group}.results.json").read_bytes())
        assert data["warmups"] == (budgets.count(32) if group == "instructions" else 0)
        assert data["input_sha"] == digest(rows)
        assert data["rows"][0]["output_ids"] == [3]
    assert budgets.count(32) > 0 and budgets[-2:] == [512, 512]
    with pytest.raises(FileExistsError):
        rival.record(args, "engine", generate, {}, {})


def test_external_prompts_do_not_move_model_paths(tmp_path):
    inputs = tmp_path / "transfer.json"
    prompts = [{"index": 4, "prompt": [20, 21]}]
    inputs.write_text(json.dumps({"transfer": prompts}))
    args = SimpleNamespace(path=tmp_path / "checkpoint", out=tmp_path, groups=["transfer"])
    settings = {"model": str(args.path)}
    rival.record(
        args,
        "engine",
        lambda ids, n: ([ids[-1], rival.STOP[0]], {}),
        settings,
        {},
        inputs_file=inputs,
    )
    trial = json.loads((tmp_path / "engine.transfer.results.json").read_bytes())
    assert trial["input_sha"] == digest(prompts)
    assert trial["configuration"] == settings
    assert trial["rows"][0]["output_ids"] == [21]


def test_eagle3_counters_require_the_same_files_and_draft_settings(tmp_path, monkeypatch):
    import argparse
    import hashlib

    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    args = parser.parse_args(
        ["--path", str(tmp_path), "--out", str(tmp_path), "--eagle3", "--length", "3"]
    )
    assert rival.name_for(args) == "v_eagle3_3"
    monkeypatch.setattr(rival, "load", lambda *args, **opts: opts)
    assert rival.selected(args, counters=True)["eagle3"]
    args.shared_head = True
    with pytest.raises(ValueError, match="EAGLE3"):
        rival.selected(args)

    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"abc")
    monkeypatch.setattr(rival, "EAGLE_FILES", {checkpoint.name: hashlib.sha256(b"abc").hexdigest()})
    spec = rival.eagle_settings(tmp_path, 3)
    assert spec == {"method": "eagle3", "model": str(tmp_path), "num_speculative_tokens": 3}
    settings = {
        "input_tokenizer_revision": "tokenizer",
        "checkpoint_revision": "target",
        "draft_revision": rival.EAGLE_REV,
        "speculative_config": spec,
    }
    trial = {"configuration": settings, "input_sha": hashlib.sha256(b"[]").hexdigest()}
    rival_counts.check_inputs(trial, [], settings)
    for key, changed in [
        ("num_speculative_tokens", 5),
        ("method", "dspark"),
        ("quantization", "fp8"),
    ]:
        altered = dict(settings, speculative_config={**spec, key: changed})
        with pytest.raises(ValueError, match=key):
            rival_counts.check_inputs(trial, [], altered)
    checkpoint.write_bytes(b"x")
    with pytest.raises(ValueError, match="Changed EAGLE3"):
        rival.eagle_settings(tmp_path, 3)


def test_dspine_verifier_head_is_independent_of_draft_head(tmp_path, monkeypatch):
    import argparse

    from benchmarks.nvfp4.comparison.spine_head import configure

    cfg = {
        "num_hidden_layers": 5,
        "block_size": 16,
        "dflash_config": {"selected_prefix_last_write_refine": {"head_topk": 16}},
    }
    checkpoint = tmp_path / "config.json"
    checkpoint.write_text(json.dumps(cfg))
    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    args = parser.parse_args(
        ["--path", str(tmp_path), "--out", str(tmp_path), "--dspine", "--lm-head", "nv4"]
    )
    monkeypatch.setattr(rival, "load", lambda *args, **opts: opts)
    for block in (16, 24, 32):
        draft = configure(tmp_path, block)
        assert draft["has_own_lm_head"] and draft["block_size"] == block
        assert draft["code_bridge_second_pass"] == {
            "mode": "serial_table",
            "first_exact": 4,
            "head_topk": 16,
        }
        assert json.loads(checkpoint.read_text()) == cfg
        args.length = block - 1
        assert rival.name_for(args) == f"v_spine_{block}k16_separate_head_nv4"
        options = rival.selected(args)
        assert options["dspine"] and options["lm_head"] == "nv4"
    args.dspine = False
    with pytest.raises(ValueError, match="extended"):
        rival.selected(args)
    args.dspine, args.length = True, 3
    with pytest.raises(ValueError, match="15, 23 or 31"):
        rival.selected(args)


def test_kernel_variants_propagate_to_counter_and_timing_jobs(tmp_path, monkeypatch):
    import argparse

    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    args = parser.parse_args(
        [
            "--path",
            str(tmp_path),
            "--out",
            str(tmp_path),
            "--variant",
            "noasync",
            "--backend",
            "b12x",
        ]
    )
    assert rival.name_for(args) == "v_ds_15_512_fp8_noasync_b12x"
    monkeypatch.setattr(rival, "load", lambda *args, **opts: opts)
    options = rival.selected(args, counters=True)
    assert options == {
        "topk": 512,
        "variant": "noasync",
        "backend": "b12x",
        "counters": True,
    }
    args.lm_head = "fp8"
    assert rival.name_for(args) == "v_ds_15_512_fp8_noasync_b12x_head_fp8"
    assert rival.selected(args, counters=True) == {**options, "lm_head": "fp8"}
    args.shared_head = True
    assert rival.name_for(args) == "v_ds_15_512_fp8_noasync_b12x_head_fp8_shared"
    assert rival.selected(args, counters=True)["shared_head"]
    args.matched = True
    assert rival.name_for(args) == "v_ds_15_512_fp8_noasync_b12x_head_fp8_matched_shared"
    assert rival.selected(args, counters=True)["matched"]
    args.draft_head = "nvfp4"
    with pytest.raises(ValueError, match="shared BF16"):
        rival.selected(args)
    args.matched = False
    args.lm_head = "bf16"
    assert rival.name_for(args) == "v_ds_15_512_fp8_noasync_b12x_drafthead_nvfp4_shared"
    assert rival.selected(args, counters=True)["draft_head"] == "nvfp4"
    args.shared_head = False
    with pytest.raises(ValueError, match="shared BF16"):
        rival.selected(args)
    args.shared_head = True
    args.precision = "nv4"
    with pytest.raises(ValueError, match="FP8 draft"):
        rival.selected(args)


def test_mixed_head_export_preserves_body_and_source_shard(tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    from benchmarks.nvfp4.comparison import quantize_head as h

    source = tmp_path / "nv_kv16"
    source.mkdir()
    h.write(source / "config.json", {"quantization_config": {"ignore": ["lm_head"]}})
    h.write(
        source / "hf_quant_config.json",
        {"quantization": {"exclude_modules": ["lm_head"]}},
    )
    weights = torch.arange(48, dtype=torch.bfloat16).view(6, 8)
    body = torch.ones(4)
    orig = {h.HEAD: weights, "model.norm.weight": body}
    save_file(orig, source / "last.safetensors")
    names = {f"projection.{i}.weight_scale_2": "first.safetensors" for i in range(252)}
    names.update({k: "last.safetensors" for k in orig})
    h.write(
        source / h.INDEX,
        {"weight_map": names, "metadata": {"total_size": 100 + h.size(orig)}},
    )
    ds = tmp_path / "flat_dspark"
    ds.mkdir()
    h.write(ds / "config.json", {"block_size": 15})
    save_file(orig, ds / "model.safetensors")
    with pytest.raises(ValueError, match="different draft head"):
        h.share(tmp_path, weights + 1)
    h.convert(
        torch.ones(2, 8),
        weights,
        tmp_path,
        path=tmp_path,
        modes=["fp8"],
        share_draft=True,
    )
    shared = tmp_path / "shared_dspark"
    assert json.loads((shared / "config.json").read_bytes()) == {"block_size": 15}
    draft = load_file(shared / "model.safetensors")
    assert h.HEAD not in draft and torch.equal(draft["model.norm.weight"], body)
    out = tmp_path / "nv_kv16_head_fp8"
    cfg = json.loads((out / "config.json").read_bytes())["quantization_config"]
    assert cfg["quantized_layers"]["lm_head"] == {"quant_algo": "FP8"}
    assert cfg["quantized_layers"]["projection.0"]["quant_algo"] == "NVFP4"
    exported = load_file(out / "last.safetensors")
    manifest = json.loads((out / h.INDEX).read_bytes())
    assert manifest["metadata"]["total_size"] == 100 + h.size(exported)
    assert all(manifest["weight_map"][key] == "last.safetensors" for key in exported)
    assert torch.equal(exported["model.norm.weight"], body)
    assert exported[h.HEAD].dtype == torch.float8_e4m3fn
    approx = exported[h.HEAD].float() * exported["lm_head.weight_scale"]
    assert torch.allclose(approx, weights.float(), rtol=0.065)
    assert torch.equal(load_file(source / "last.safetensors")[h.HEAD], weights)
    with pytest.raises(ValueError, match="do not match"):
        h.convert(torch.ones(2, 8), weights + 1, tmp_path, path=tmp_path, modes=["nv4"])


def test_benchmark_race_reselects_fastest_in_paired_request_draws():
    # Both controls tie on the original two prompts, but win on different requests.
    own = [[result([2], 1), result([2], 1)]]
    a = [[result([2], 1), result([2], 3)]]
    b = [[result([2], 3), result([2], 1)]]
    race = paired.fastest(own, {"a": a, "b": b})
    assert race["speedup"] == 2
    assert race["speedup_95_reselecting_fastest"] == [1, 2]
    assert 2000 < race["draws_won"]["b"] < 3000
    with pytest.raises(ValueError, match="Mismatched"):
        paired.fastest(own, {"a": a, "b": [b[0][:1]]})


def test_failed_answers_still_take_time_in_answer_rate():
    a = [[result([2], 1), result([2], 7)]]
    rates = paired.relative(a, a, marks=[(1, 0), (0, 0)])["correct_per_second"]
    assert rates == {"candidate": 125, "baseline": 0, "ratio": None}


def test_stock_vllm_trace_partitions_every_event_and_rejects_a_changed_layout():
    from benchmarks.nvfp4.comparison.rival_trace import PASSES, split

    mm = "_ZN7cutlass"
    one = ["_prepare_pos_seq_lens_kernel"]
    one += [mm, "flash_fwd_splitkv", mm, mm, mm] * 36
    one += [mm, "_gather_draft_sampled_kernel", "_prepare_dflash_inputs_kernel"]
    one += [mm] * 27
    one += ["Memcpy DtoH", "update"]
    windows = [(name, 0, 1000) for name in one * PASSES]
    result = split(windows)
    assert result["total"] == len(one)
    assert result["draft_head"] == result["target_head"] == result["copies"] == 1
    assert result["attention"] == result["gate_up"] == result["down"] == 36
    with pytest.raises(ValueError, match="Unexpected matrix count"):
        split(windows[:2] + windows[3:])


def test_xpress_trace_finds_the_head_before_refinement_and_validates_each_round():
    from benchmarks.nvfp4.comparison.rival_trace import PASSES, split

    mm = "_ZN7cutlass"
    one = ["_prepare_pos_seq_lens_kernel"]
    one += [mm, "flash_fwd_splitkv", mm, mm, mm] * 36
    one += [mm, "_gather_draft_sampled_kernel", "_prepare_dflash_inputs_kernel"]
    one += [mm] * 26 + [mm + "_vocab"] + [mm] * 3
    one += ["_xpress_latent_kernel", mm, "activation", mm, "_xpress_topc_argmax_to_blk_kernel"] * 2
    one += ["update"]
    events = [(name, 0, 3000 if name.endswith("_vocab") else 1000) for name in one * PASSES]
    result = split(events, xpress_passes=2)
    assert result["total"] == len(one) + 2
    assert result["draft_head"] == 3
    assert result["xpress_refinement"] == 10
    assert result["draft_search_and_update"] == 4
    with pytest.raises(ValueError, match="Unexpected matrix count"):
        split(events, xpress_passes=3)
    first = one.index("_xpress_latent_kernel")
    events[first], events[first + 1] = events[first + 1], events[first]
    with pytest.raises(ValueError, match="Unexpected XPress kernel order"):
        split(events, xpress_passes=2)
    events[first + 1] = ("missing", 0, 1000)
    with pytest.raises(ValueError, match="Unexpected XPress refinement count"):
        split(events, xpress_passes=2)


def test_compiled_control_parallel_successors_are_a_greedy_chain():
    import torch

    from benchmarks.nvfp4.comparison.torchchain import D, transition

    gen = torch.Generator().manual_seed(78)
    root = torch.tensor([1])
    left, right = torch.randn(2, 64, 4, generator=gen)
    scores = torch.randn(D, 64, generator=gen)
    for topk in (1, 8, 32, 64):
        prev = root
        seq = []
        for row in scores:
            values, ids = torch.topk(row, topk)
            best = (values + (left[prev] * right[ids]).sum(-1)).argmax()
            prev = ids[best]
            seq.append(prev.item())
        assert transition(root, scores, (left, right), topk).tolist() == seq


def test_sm120_layout_matches_every_fp4_and_scale_offset():
    import torch

    from benchmarks.nvfp4.diagnostics.layout import row_major

    rng = torch.Generator().manual_seed(5090)
    bits = torch.randint(256, (2, 3, 512), dtype=torch.uint8, generator=rng)
    scales = torch.randint(126, (2, 3, 64), dtype=torch.uint8, generator=rng)
    values, factors = row_major(bits, scales)
    assert values.shape == (32, 96)
    assert factors.shape == (32, 12)
    assert factors.dtype == torch.float8_e4m3fn
    # Independent scalar offsets from feedback.cu, including partial 128-row groups.
    for row in range(32):
        for g in range(12):
            hi = row % 16 // 8
            base = row % 8 * 16 + g % 2 * 8 + hi + (g % 4 // 2) * 2
            a = bits[row // 16, g // 4].view(-1, 4)
            expected = torch.cat((a[base], a[base + 4]))
            assert torch.equal(values[row, g * 8 : g * 8 + 8], expected)
            scale = scales[row // 16, g // 4, row % 8 * 8 + hi * 4 + g % 4]
            assert factors.view(torch.uint8)[row, g] == scale
    with pytest.raises(ValueError):
        row_major(bits, scales[:, :-1])


def test_matched_export_splits_packed_groups_without_requantizing(monkeypatch):
    import torch

    from benchmarks.nvfp4.comparison import matched

    monkeypatch.setattr(matched, "GROUPS", {"qkv": (("self_attn.q", 16), ("self_attn.k", 16))})
    bits = torch.stack([torch.full((1, 512), v, dtype=torch.uint8) for v in [0x23, 0x57]])
    scales = torch.ones((2, 1, 64), dtype=torch.uint8)
    data = {"qkv.bits": bits, "qkv.scales": scales, "qkv.global": torch.tensor(0.375)}
    result = dict(matched.layer(data, 4))
    assert len(result) == 6
    for p, val in (("q", 0x23), ("k", 0x57)):
        key = "model.layers.4.self_attn." + p + "_proj."
        assert result[key + "weight"].eq(val).all()
        assert result[key + "weight_scale"].view(torch.uint8).eq(1).all()
        assert result[key + "weight_scale_2"] == 0.375
        with pytest.raises(ValueError):
            matched.replace(result, key + "weight", bits)


def test_runtime_can_read_the_same_nvidia_packed_values(monkeypatch):
    import torch

    from benchmarks.nvfp4.comparison import crossover, matched

    group = (("self_attn.q", 16), ("self_attn.k", 16))
    monkeypatch.setattr(matched, "GROUPS", {"qkv": group})
    rng = torch.Generator().manual_seed(5090)
    bits = torch.randint(256, (2, 2, 512), dtype=torch.uint8, generator=rng)
    scales = torch.randint(1, 127, (2, 2, 64), dtype=torch.uint8, generator=rng)
    data = {"qkv.bits": bits, "qkv.scales": scales, "qkv.global": torch.tensor(0.375)}
    result = dict(matched.layer(data, 0))
    (actual, factors), scalar = crossover.packed(result.__getitem__, 0, group)
    assert torch.equal(actual, bits) and torch.equal(factors, scales)
    assert scalar == 0.375
    result["model.layers.0.self_attn.k_proj.weight_scale_2"].mul_(2)
    with pytest.raises(ValueError, match="different scales"):
        crossover.packed(result.__getitem__, 0, group)


def test_llama_probe_distinguishes_linear_fork_and_tree_settings():
    from benchmarks.nvfp4.comparison import llama

    assert llama.mode(False, None) == ("", llama.COMMIT, [])
    assert llama.mode(True, None) == ("_fork", llama.TREE_COMMIT, [])
    suffix, revision, switches = llama.mode(False, (4, 24))
    assert suffix == "_pc4n24" and revision == llama.TREE_COMMIT
    assert switches == [
        "--spec-dspark-pctree",
        "--spec-dspark-pctree-k",
        "4",
        "--spec-dspark-pctree-n",
        "24",
    ]
    for bad in ((0, 16), (33, 16), (4, 1), (4, 257)):
        with pytest.raises(ValueError, match="branching"):
            llama.mode(False, bad)


def test_frozen_families_keep_the_selected_control_when_another_engine_wins():
    from benchmarks.nvfp4.comparison.report import TIMED, fresh_panel

    a, b = TIMED["fresh"]
    prompts = {k: [{"index": 42, "prompt": [i]}] for i, k in enumerate((a, b))}
    plan = {
        "candidate": "local",
        "competitor": "initial",
        "families": {"one": "initial", "two": "winner"},
        "protocol": {"inputs": {k: {"count": 1, "sha256": digest(v)} for k, v in prompts.items()}},
    }
    rows = {
        "local": {k: [result([12, 13])] for k in prompts},
        "initial": {k: [result([12], elapsed=2)] for k in prompts},
        "winner": {k: [result([12])] for k in prompts},
    }
    marks = {name: {k: [True] for k in prompts} for name in rows}
    report = fresh_panel(plan, "local", "initial", rows, marks, prompts)
    assert report["preselected"] == "initial"
    assert report["fresh"]["fastest"] == "winner"
    assert report["fresh"]["speedup"] == 2
    assert report["fresh"]["paired"]["initial"]["speedup"] == 4
    assert report[b]["paired"]["winner"]["correct_per_second"]["ratio"] == 1
    with pytest.raises(ValueError, match="frozen entrants"):
        fresh_panel(plan, "local", "winner", rows, marks, prompts)
    with pytest.raises(ValueError, match="Incomplete"):
        fresh_panel(plan, "local", "initial", {**rows, "winner": {}}, marks, prompts)
    prompts[b][0]["prompt"].append(4)
    with pytest.raises(ValueError, match="prompts"):
        fresh_panel(plan, "local", "initial", rows, marks, prompts)


def test_panel_rejects_missing_launch_and_changed_runtime(tmp_path):
    revision = rival.REQUEST["revision"]
    prompts = [{"index": 42, "prompt": [1, 2]}]
    rows = rival.measure(prompts, 512, lambda p, n: ([3, 151645], {"cached_tokens": 0}))
    batch = {"input_sha": digest(prompts), "limit": 512, "rows": {"a": rows}}
    raw = {
        "environment": {"model_revision": revision, "weight_sha": "abc"},
        "policies": {"a": {"topk": 8}},
        "groups": {"fresh_math": batch},
    }
    plan = {
        "candidate": "a",
        "settings": raw["policies"]["a"],
        "fingerprints": raw["environment"].copy(),
        "families": {"engine": "b"},
        "family_settings": {"engine": {"configuration": {}, "runtime": {"packages": {}}}},
        "protocol": {
            "held_out_timing": ["fresh_math"],
            "independent_launches_per_engine": 2,
            "inputs": {"fresh_math": {}},
        },
    }
    assert protocol.frozen_settings(plan, "b") == ({}, {"packages": {}})
    assert protocol.frozen_settings(plan, "reference") is None
    files = [tmp_path / "a", tmp_path / "b"]
    for path in files:
        path.write_text(json.dumps(raw))
    inputs = {"fresh_math": prompts}
    assert protocol.collect("a", files, inputs, plan=plan)[0] == {"fresh_math": rows}
    with pytest.raises(ValueError, match="frozen launch"):
        protocol.collect("a", files[:1], inputs, plan=plan)
    raw["environment"]["weight_sha"] = "def"
    files[-1].write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="frozen engine"):
        protocol.collect("a", files, inputs, plan=plan)


def test_rerank_by_correct_answers_and_check_identical_output_subset():
    own = [[dict(result([2], 1), passed=True), dict(result([4], 1), passed=True)]]
    fast = [[dict(result([2], 1), passed=True), dict(result([1, 1, 1, 1], 2), passed=False)]]
    good = [[dict(result([2], 2), passed=True), dict(result([4], 2), passed=True)]]
    controls = {"long": fast, "accurate": good}
    assert paired.fastest(own, controls)["fastest"] == "long"
    race = paired.fastest(own, controls, measure="correct")
    assert race["fastest"] == "accurate"
    assert race["candidate_correct_s"] == 1000
    assert race["speedup"] == 2
    assert race["competitors"]["long"] == pytest.approx(1000 / 3)
    identical = paired.relative(own, fast)["identical_replies_and_stops"]
    assert identical["requests"] == 1
    assert identical["speedup"] == 1


def test_transfer_can_change_the_winner_and_reject_incomplete_groups(monkeypatch):
    from benchmarks.nvfp4.comparison import transfer

    local = [result([2, 3], 1)]
    controls = {"selected": [result([2], 2)], "faster": [result([2], 1)]}
    rows = {"local": local, "reference": local, **controls}
    args = SimpleNamespace(
        policy="local",
        against="selected",
        local_runs=["live"],
        external_runs=["out"],
        fp16_runs=["ref"],
        control=[["faster", "other"]],
    )
    inputs = {"transfer": []}

    def collect(key, paths, data):
        return ({"transfer": rows[key]} if key != "missing" else {}), paths

    monkeypatch.setattr(transfer, "collect", collect)
    data, paths = transfer.entrants(args, inputs)
    assert paths["faster"] == ["other"]
    summary = transfer.summarize(
        {k: v["transfer"] for k, v in data.items()}, [[0]], args.policy, args.against
    )
    assert summary["comparison"]["speedup"] == 4
    assert summary["fastest"]["speedup"] == 2
    assert summary["fastest"]["fastest"] == "faster"
    args.control = [["missing", "dir"]]
    with pytest.raises(ValueError, match="Missing transfer"):
        transfer.entrants(args, inputs)
    args.control = [["selected", "another"]]
    with pytest.raises(ValueError, match="duplicate"):
        transfer.entrants(args, inputs)


def test_request_rates_use_fp16_length_and_charge_for_empty_responses():
    from benchmarks.nvfp4.comparison.paired import request_costs

    def row(i, n, duration):
        return {"index": i, "output_ids": [1] * n, "terminal_id": 151645, "total_ms": duration}

    ref = [row(0, 1, 1), row(1, 31, 1), row(2, 32, 1), row(3, 512, 1)]
    local = [row(0, 0, 3), row(1, 50, 2), row(2, 64, 8), row(3, 50, 10)]
    controls = {
        "quick": [row(0, 0, 1), row(1, 10, 1), row(2, 2, 8), row(3, 2, 10)],
        "slow_start": [row(0, 1, 5), row(1, 2, 5), row(2, 64, 16), row(3, 50, 10)],
    }
    costs = request_costs(ref, local, controls)
    assert costs["ref_0_31"]["fastest"] == "quick"
    assert costs["ref_0_31"]["speedup"] == 2
    assert costs["ref_0_31"]["wall_time_ratio"] == pytest.approx(0.4)
    sample = costs["ref_0_31"]["per_request_rates"]
    assert sample["defined"] == sample["at_least_twice_as_fast"] == 1
    assert sample["p10_median_p90"] == [2.5] * 3
    assert costs["ref_32_127"]["fastest"] == "slow_start"
    assert costs["ref_256_512"]["speedup"] == 1
    with pytest.raises(ValueError, match="ordered"):
        request_costs(ref, list(reversed(local)), controls)


def test_time_variation_is_separate_from_resampling_prompts():
    from benchmarks.nvfp4.comparison.report import launch_rates

    plan = {
        "candidate": "a",
        "families": {"first": "b", "second": "c"},
        "protocol": {"independent_launches_per_engine": 2},
    }

    def record(**groups):
        return {"timings": {g: {"visible_tokens": 1, "wall_ms": ms} for g, ms in groups.items()}}

    files = {
        "a": [record(x=1, y=1), record(x=2, y=2)],
        "b": [record(x=1), record(y=3), record(x=3), record(y=3)],
        "c": [record(x=2, y=4), record(x=2, y=3)],
    }
    stats = launch_rates(files, plan, ["x", "y"])
    assert stats["speedup_by_launch"] == [2, 1.25]
    assert stats["slowest_candidate_over_fastest_control"] == 1
    files["b"].pop()
    with pytest.raises(ValueError, match="timing per group"):
        launch_rates(files, plan, ["x", "y"])


def test_forced_rival_keeps_fp16_stops_and_cap_separate_from_actual_reply():
    from benchmarks.nvfp4.comparison.rival_forced import sequences

    live = result([9])
    saved = result([5] * 512, stop=None)
    inputs = [{"index": 42, "prompt": [1, 2, 3]}]
    batch = {"group": "instructions", "limit": 512, "input_sha": digest(inputs), "rows": [live]}
    trial = {
        "environment": {"model_revision": rival.REQUEST["revision"]},
        "policies": {"reference": None},
        "groups": {"instructions": {**batch, "rows": {"reference": [saved]}}},
    }
    expected = ([1, 2, 3], [9, 151645], [5] * 512)
    assert list(sequences(batch, inputs, "instructions", trial)) == [expected]
    saved["output_ids"].pop()
    with pytest.raises(ValueError, match="cap"):
        list(sequences(batch, inputs, "instructions", trial))
    saved["terminal_id"] = 151645
    assert next(sequences(batch, inputs, "instructions", trial))[-1][-1] == 151645
    batch["input_sha"] = "different"
    with pytest.raises(ValueError, match="differ"):
        list(sequences(batch, inputs, "instructions", trial))


def test_server_controls_select_the_actual_exported_output_precision(tmp_path):
    from benchmarks.nvfp4.comparison.servers import checkpoint

    assert checkpoint(tmp_path, "bf16") == tmp_path / "nv_kv16"
    target = tmp_path / "nv_kv16_head_fp8"
    target.mkdir()
    (target / "head.json").write_text('{"format": "fp8"}')
    assert checkpoint(tmp_path, "fp8") == target
    (target / "head.json").write_text('{"format": "nv4"}')
    with pytest.raises(ValueError, match="Wrong output"):
        checkpoint(tmp_path, "fp8")


def test_trt_feedback_keeps_runtime_counters_distinct_from_generated_tokens():
    from benchmarks.nvfp4.comparison.servers import trt_feedback

    result = SimpleNamespace(outputs=[SimpleNamespace(finish_reason="stop")])
    assert trt_feedback(result) == {"finish_reason": "stop", "cached_tokens": 0}
    result.cached_tokens = 1
    result.spec_dec_totals = (3, 11)
    result.per_pos_drafted = [4, 4, 3, 0]
    assert trt_feedback(result) == {
        "finish_reason": "stop",
        "cached_tokens": 1,
        "accepted_draft_tokens": 3,
        "drafted_tokens": 11,
        "spec_verify_ct": 4,
    }
    result.spec_dec_totals = (7, 6)
    with pytest.raises(ValueError, match="speculation"):
        trt_feedback(result)


@pytest.mark.parametrize("source", ["zlab", "zeng", "arbora"])
def test_trt_checks_draft_bytes_and_keeps_dspark_fields_separate(tmp_path, monkeypatch, source):
    import hashlib

    from benchmarks.forktree.prepare import CHECKSUMS
    from benchmarks.nvfp4.comparison.servers import trt_speculation

    spark = trt_speculation(tmp_path, 11)
    assert spark["decoding_type"] == "DSpark"
    assert spark["markov_head_type"] == "vanilla" and spark["markov_rank"] == 256
    assert spark["block_size"] == spark["max_draft_len"] == 11
    directory = tmp_path / ("flat_dflash" if source == "zlab" else "dflash2_" + source)
    directory.mkdir()
    flash_fields = {
        "block_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 151669,
    }
    config = {
        "architectures": ["DFlash2DraftModel"],
        "dtype": None,
        "model_type": "qwen3",
        "is_causal": False,
        "head_dim": 128,
        "qk_rope_head_dim": 64,
        "dflash_config": {
            **flash_fields,
            "target_layer_ids": spark["target_layer_ids"],
            "attention_mode": "gqa",
        },
    }
    if source == "zeng":
        config = {
            **flash_fields,
            "architectures": ["DFlash2DraftModel"],
            "speculators_model_type": "dflash2",
            "transformer_layer_config": {"model_type": "qwen3"},
            "dtype": "bfloat16",
            "aux_hidden_state_layer_ids": [2, 10, 18, 26, 34],
            "sliding_window_non_causal": True,
        }
    for filename in ("config.json", "model.safetensors"):
        data = json.dumps(config).encode() if filename == "config.json" else filename.encode()
        (directory / filename).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        if source == "zlab":
            monkeypatch.setitem(CHECKSUMS, "dflash/" + filename, digest)
        else:
            monkeypatch.setitem(rival.DFLASH2[source], filename, digest)
    flash = trt_speculation(tmp_path, 15, source)
    exported = directory if source == "zlab" else tmp_path / (directory.name + "_trt")
    assert flash == {
        "decoding_type": "DFlash",
        "speculative_model": str(exported),
        "max_draft_len": 15,
        "attention_backend": "VANILLA",
        "mask_token_id": 151669,
        "target_layer_ids": spark["target_layer_ids"],
    }
    if source != "zlab":
        assert (exported / "model.safetensors").samefile(directory / "model.safetensors")
        assert json.loads((directory / "config.json").read_bytes()) == config
        expected = {
            "model_type": "qwen3",
            "dtype": "bfloat16",
            "architectures": ["DFlash2DraftModel"],
            "is_causal": False,
            "dflash_config": {**flash_fields, "target_layer_ids": spark["target_layer_ids"]},
        }
        if source == "arbora":
            expected.update(head_dim=128, dflash_config=config["dflash_config"])
        assert json.loads((exported / "config.json").read_bytes()) == expected
        assert trt_speculation(tmp_path, 15, source) == flash
        (exported / "config.json").write_text("{}")
        with pytest.raises(ValueError, match="out of date"):
            trt_speculation(tmp_path, 15, source)
    (directory / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="model.safetensors"):
        trt_speculation(tmp_path, 15, source)


def test_dspine_tree_requires_patched_environment_and_tencent_weights(tmp_path, monkeypatch):
    import os
    import sys

    from benchmarks.nvfp4.comparison import servers, spine_tree

    chain = tmp_path / "dspine"
    tree = tmp_path / "spine_tree"
    chain.mkdir()
    tree.mkdir()
    weights = chain / "model.safetensors"
    weights.touch()
    (chain / "config.json").write_text('{"architectures": ["DSpine"], "block_size": 16}')
    cfg = {"architectures": ["DFlash"], "block_size": 48}
    (tree / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="revision"):
        spine_tree.stage(tmp_path, 48)
    monkeypatch.setattr(spine_tree, "verify", lambda p: None)
    with pytest.raises(ValueError, match="width"):
        spine_tree.stage(tmp_path, 31)
    with pytest.raises(ValueError, match="--spine"):
        servers.sglang(tmp_path, 15, tree_nodes=48)
    with pytest.raises(ValueError, match="--length"):
        servers.sglang(tmp_path, 7, spine="bf16", tree_nodes=48)
    monkeypatch.setattr(spine_tree, "check_install", lambda: None)
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(Engine=lambda **kw: kw))
    monkeypatch.setattr(os, "environ", {})
    name, settings, _, model = servers.sglang(tmp_path, 15, spine="bf16", tree_nodes=32)
    assert name == "s_nv_kv16_spine_bf16_tree32"
    assert model["speculative_num_draft_tokens"] == 32
    assert model["page_size"] == 1 and model["disable_radix_cache"]
    assert "speculative_dspark_block_size" not in model
    assert settings["tree_revision"] == spine_tree.REVISION
    assert settings["plugin_revision"] == spine_tree.PLUGIN
    assert settings["tree"] == os.environ and os.environ["RDF2_TREE_SPEC"] == "32:31"
    dest = spine_tree.stage(tmp_path, 32)
    assert (dest / weights.name).samefile(weights)
    assert json.loads((dest / "config.json").read_text()) == dict(cfg, block_size=32)
    with pytest.raises(ValueError, match="fresh environment"):
        spine_tree.enable(tmp_path, 64)
    (dest / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="has changed"):
        spine_tree.stage(tmp_path, 32)


def test_sglang_mixed_aliases_only_compatible_projections(tmp_path):
    from benchmarks.nvfp4.comparison.servers import sglang_mixed

    src = tmp_path / "mixed"
    src.mkdir()
    fp4 = {"quant_algo": "NVFP4", "group_size": 16}
    fp8 = {"quant_algo": "FP8"}
    tensors = src / "model.safetensors"
    tensors.write_bytes(b"original")
    layers = {"lm_head": fp8}
    for i in range(36):
        for name in ("self_attn.q", "self_attn.k", "self_attn.v", "mlp.gate", "mlp.up"):
            layers[f"model.layers.{i}.{name}_proj"] = fp4
    cfg = {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
    config = src / "config.json"
    config.write_text(json.dumps({"quantization_config": cfg}))
    dest = sglang_mixed(src)
    assert sglang_mixed(src) == dest and (dest / tensors.name).samefile(tensors)
    exported = json.loads((dest / config.name).read_bytes())["quantization_config"]
    for name in ("model.layers.35.self_attn.qkv_proj", "model.layers.0.mlp.gate_up_proj"):
        assert exported["quantized_layers"][name] == fp4
        assert (
            name not in json.loads(config.read_bytes())["quantization_config"]["quantized_layers"]
        )
    assert exported["quantized_layers"]["lm_head"] == fp8
    layers["model.layers.0.mlp.up_proj"] = fp8
    config.write_text(json.dumps({"quantization_config": cfg}))
    with pytest.raises(ValueError, match="Incompatible"):
        sglang_mixed(src)


def test_reduced_dspark_vocabulary_aligns_successor_tables_and_keeps_both_stops(
    tmp_path, monkeypatch
):
    import argparse

    import torch

    from benchmarks.nvfp4.comparison import prune

    col = torch.arange(1024, dtype=torch.float)[:, None]
    w = {prune.LEFT: col, prune.RIGHT: -col, prune.HEAD: col * 2}
    reduced = prune.prune(w, 768, [0, 3])
    ids = torch.arange(768) + reduced["d2t"]
    assert ids.tolist() == [0, 3, *range(258, 1024)]
    assert torch.equal(reduced[prune.RIGHT], -col[ids])
    assert torch.equal(reduced[prune.HEAD], 2 * col[ids])
    assert prune.LEFT not in reduced and w[prune.LEFT].shape == (1024, 1)
    with pytest.raises(ValueError, match="two full Markov tables"):
        prune.prune({**w, prune.RIGHT: col[:32]}, 768, [0, 3])

    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    args = parser.parse_args(["--path", str(tmp_path), "--out", "out", "--draft-vocab", "98304"])
    monkeypatch.setattr(rival, "load", lambda *args, **kw: kw)
    assert rival.name_for(args).endswith("_vocab_98304")
    assert rival.selected(args)["draft_vocab"] == 98304
    args.shared_head = True
    with pytest.raises(ValueError, match="own FP8-draft"):
        rival.selected(args)


def test_joint_vocabulary_includes_both_stops_and_a_large_successor(tmp_path):
    import argparse

    import torch

    from benchmarks.nvfp4.comparison import prune

    left = torch.ones(1024, 1)
    right = torch.zeros_like(left)
    right[997] = 20
    ids = prune.joint_ids(left, right, [1000, 1001], 8)
    assert ids.tolist() == [0, 1, 2, 3, 4, 997, 1000, 1001]

    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    args = parser.parse_args(["--path", str(tmp_path), "--out", "out", "--joint-ranking"])
    with pytest.raises(ValueError, match="requires a reduced vocabulary"):
        rival.selected(args)
    args.draft_vocab = 32768
    assert rival.name_for(args).endswith("_vocab_32768_joint")


def test_trt_cublas_selection_only_applies_to_quantized_output_during_construction():
    from torch import nn

    from benchmarks.nvfp4.comparison import servers

    class Method:
        pass

    class Head(nn.Module):
        def __init__(self, width=rival.VOCAB, fn=Method):
            super().__init__()
            self.out_features, self.enable_cuda_core = width, True
            self.quant_method = fn()

    class Embedding(Head):
        pass

    m = nn.Module()
    with servers.cublas_head(Head, Method) as selected:
        m.output, m.embedding, m.lin, m.other = Head(), Embedding(), Head(512), Head(fn=object)
    m.future = Head()
    assert selected == {id(m.output)}
    assert not m.output.enable_cuda_core
    assert all(child.enable_cuda_core for child in (m.embedding, m.lin, m.other, m.future))


def test_swap_checks_every_tensor_before_mutating_the_captured_state(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    from benchmarks.nvfp4.comparison.head_swap import exchange, matches

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    head, right, offsets = torch.ones(4, 2), torch.ones(4, 1), torch.arange(4)
    model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=head),
        model=SimpleNamespace(markov_head=SimpleNamespace(markov_w2=SimpleNamespace(weight=right))),
        draft_id_to_target_id=offsets,
    )
    spec = SimpleNamespace(
        model=model, _d2t_scatter_index=torch.zeros_like(offsets), _draft_scatter_buf=torch.ones(7)
    )
    worker = SimpleNamespace(model_runner=SimpleNamespace(speculator=spec))
    tensors = {"lm_head.weight": head, "markov_head.markov_w2.weight": right, "d2t": offsets}
    old, new = tmp_path / "old", tmp_path / "new"
    save_file(tensors, old)
    save_file({key: val + 1 for key, val in tensors.items()}, new)
    offsets[1] = 5
    with pytest.raises(ValueError, match="original DSpark"):
        exchange(worker, old, new)
    assert head.eq(1).all()
    offsets[1] = 1
    ptr = head.data_ptr()
    assert exchange(worker, old, new)[0] == ptr
    assert head.eq(2).all() and right.eq(2).all()
    assert spec._d2t_scatter_index.tolist() == [1, 3, 5, 7]
    assert torch.isneginf(spec._draft_scatter_buf).all()

    row = {"index": 5, "output_ids": [42], "terminal_id": 7}
    assert matches([row], [{**row, "terminal_id": None}]) == {"first": 1, "replies": 0}


def test_twice_fastest_slack_is_paired_and_charges_stops():
    row = {**result([8, 9], 2), "ttft_ms": 1.0, "block_lengths": [2]}
    a = [[result([8, 9], 2), result([8, 9], 6)]]
    b = [[result([8, 9], 6), result([8, 9], 2)]]
    race = paired.fastest([[row, row]], {"a": a, "b": b})
    budget = race["twice_fastest"]
    assert budget["target_tokens_s"] == 1000
    assert budget["required_pass_ms"] == budget["pass_ms"] == 1
    assert budget["required_decisions_per_pass"] == budget["decisions_per_pass"] == 2
    assert budget["slack_us_per_pass"] == 0
    assert budget["slack_us_per_pass_95"] == [-1000, 0]
    assert 4500 < budget["draws_exhausted_by_first_token"] < 5500


def test_twice_fastest_budget_distinguishes_missing_data_and_impossible_goals():
    row = {**result([8], 3), "ttft_ms": 2.0, "block_lengths": [1]}
    controls = {"c": [[result([8], 2)]]}
    budget = paired.fastest([[row]], controls)["twice_fastest"]
    assert budget["required_pass_ms"] is None
    assert budget["required_decisions_per_pass"] is None
    assert budget["slack_us_per_pass"] == -2000
    assert budget["draws_exhausted_by_first_token"] == 10000
    assert "twice_fastest" not in paired.fastest(controls["c"], controls)
    first = {**result([8], 1, None), "ttft_ms": 1.0, "block_lengths": []}
    assert "twice_fastest" not in paired.fastest([[first]], controls)


def test_frozen_disagreement_keeps_first_launch_for_all_groups():
    protocol_spec = {
        "inputs": {"fresh_math": {}, "extra_math": {}},
        "held_out_timing": ["fresh_math"],
        "independent_launches_per_engine": 2,
        "on_disagreement": "first_complete_launch",
    }
    # The second launch is faster. Only the untimed group's stop differs.
    runs = {
        "fresh_math": [[result([1], 5)], [result([1], 1)]],
        "extra_math": [[result([1])], [result([1], stop=151643)]],
    }
    log = {}
    first = protocol.resolve_runs("a", runs, protocol_spec, log)
    assert first["fresh_math"][0]["total_ms"] == 5
    assert log["a"]["second"]["fresh_math"][0]["total_ms"] == 1
    assert log["a"]["groups"]["extra_math"]["changed_replies"] == 1
    assert log["a"]["groups"]["fresh_math"]["changed_replies"] == 0
    assert log["a"]["aggregation"] == "first"
    with pytest.raises(ValueError, match="frozen launch"):
        protocol.resolve_runs("a", {"fresh_math": runs["fresh_math"]}, protocol_spec, log)

    runs["extra_math"][1] = runs["extra_math"][0]
    assert protocol.resolve_runs("a", runs, protocol_spec, log) == {}
    assert log["a"]["aggregation"] == "mean"
    assert log["a"]["second"] is None
    assert protocol.average(runs["fresh_math"])[0]["total_ms"] == 3


def test_repeat_counts_distinguish_changed_paths_from_different_replies():
    a = dict(result([1, 2, 3]), block_lengths=[1, 2])
    b = dict(a, block_lengths=[2, 1])
    assert protocol.repeat_counts([a, a], [b, dict(b, output_ids=[2, 3, 4])]) == {
        "requests": 2,
        "path_only": 1,
        "changed_replies": 1,
    }
    with pytest.raises(ValueError, match="order"):
        protocol.repeat_counts([a], [dict(b, index=43)])


def test_repeat_sensitivity_scores_only_changed_engines(monkeypatch):
    from benchmarks.nvfp4.comparison import report

    prompts = {k: [{"index": 42, "prompt": [i]}] for i, k in enumerate(report.FRESH)}
    plan = {
        "candidate": "local",
        "competitor": "rival",
        "families": {"one": "rival"},
        "protocol": {"inputs": {k: {"count": 1, "sha256": digest(v)} for k, v in prompts.items()}},
    }
    rows = {k: [result([12])] for k in prompts}
    second = {k: [result([12, 13])] for k in prompts}
    outputs = {"local": rows, "reference": rows, "rival": rows}
    scores = {name: {k: [1] for k in prompts} for name in outputs}
    repeats = {
        "local": {"second": second, "aggregation": "first", "groups": {}},
        "rival": {"second": None, "aggregation": "mean", "groups": {}},
    }

    def grade_repeat(args, data, cases):
        assert data == {"local": second}
        return {"local": {k: [int(k != "extra_math")] for k in prompts}}

    monkeypatch.setattr(report, "score", grade_repeat)
    info = report.sensitivity(
        SimpleNamespace(against="rival"), plan, repeats, outputs, scores, prompts
    )
    assert info["second_panel"]["fresh"]["speedup"] == 2
    assert info["second_quality"]["local"]["fresh_math"]["lost"] == 1
    assert info["second_quality"]["local"]["fresh_exact"]["identical_replies_and_stops"] == 0
    assert "second" not in info["by_engine"]["local"]
    prompts["extra_math"][0]["prompt"].append(10)
    with pytest.raises(ValueError, match="extra_math"):
        report.fresh_panel(plan, "local", "rival", outputs, scores, prompts)
    assert outputs["local"] == rows
    assert report.sensitivity(
        None, plan, {"rival": repeats["rival"]}, outputs, scores, prompts
    ) == {"by_engine": {"rival": {"aggregation": "mean", "groups": {}}}}


def test_screening_repeats_are_separate_from_fresh_runs(tmp_path, monkeypatch):
    from benchmarks.nvfp4.comparison import report

    cases = [{"index": 42, "prompt": [1, 2]}]
    prompts = {k: cases for k in ("instructions", "math")}
    base = {
        "engine": "other",
        "configuration": {"input_tokenizer_revision": rival.REQUEST["revision"]},
        "environment": {"packages": {"torch": "same"}},
        "input_sha": digest(cases),
        "batch_size": 1,
        "context": 1152,
        "stop_ids": rival.STOP,
        "thinking": False,
        "greedy": True,
        "prefix_reuse": False,
        "limit": 512,
    }
    paths = []
    for i in range(2):
        for group in prompts:
            path = tmp_path / f"{i}-{group}.json"
            paths.append(path)
            token = 4 if i and group == "math" else 2
            path.write_text(json.dumps(dict(base, group=group, rows=[result([token], 2 - i)])))
    plan = {
        "families": {},
        "family_settings": {},
        "candidate": "mine",
        "protocol": {"initial_disagreement": "first_complete_launch"},
    }
    with pytest.raises(ValueError, match="Greedy output"):
        protocol.collect("other", paths, prompts, plan=plan)
    with pytest.raises(ValueError, match="Incomplete pair"):
        protocol.collect("other", paths[:-1], prompts, plan=plan, screening={})
    log, fresh = {}, {}
    rows, proof = protocol.collect("other", paths, prompts, plan=plan, repeats=fresh, screening=log)
    assert rows == {g: [result([2], 2)] for g in prompts}
    assert log["other"]["groups"]["math"]["changed_replies"] == 1
    assert not fresh
    marks = {"other": {g: [1] for g in prompts}}
    monkeypatch.setattr(report, "score", lambda *_: {"other": {"instructions": [1], "math": [0]}})
    summary = report.screening_sensitivity(
        None, log, {"reference": rows}, dict(marks, reference=marks["other"]), prompts
    )
    second = summary["other"]["second"]
    assert second["timing"]["tokens_s"] == 1000
    assert second["vs_first"]["math"]["lost"] == 1
    assert second["exact"]["identical_replies_and_stops"] == 1
    assert "output_ids" not in json.dumps(summary)
    plan["families"]["external"] = "other"
    hashes = [f["sha256"] for f in proof]
    plan["family_settings"]["external"] = {"primary_sha256": [hashes[:2], hashes[2:]]}
    with pytest.raises(ValueError, match="launch order"):
        protocol.resolve_screening("other", {}, proof[::-1], plan, {})

    modified = json.loads(paths[-1].read_text())
    modified["environment"]["packages"]["torch"] = "different"
    paths[-1].write_text(json.dumps(modified))
    plan["families"].clear()
    with pytest.raises(ValueError, match="screening runtime"):
        protocol.collect("other", paths, prompts, plan=plan, screening={})


def test_dflash2_uses_pinned_draft_and_validates_precision(tmp_path, monkeypatch):
    import argparse
    import hashlib

    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    base = ["--path", str(tmp_path), "--out", str(tmp_path)]
    args = parser.parse_args([*base, "--dflash2", "zeng", "--length", "11", "--lm-head", "nv4"])
    monkeypatch.setattr(rival, "load", lambda *pos, **opts: opts)
    options = rival.selected(args, counters=True)
    assert options["dflash2"] == "zeng" and options["counters"]
    assert rival.name_for(args) == "v_dflash2_zeng_11_fp8_head_nv4"
    directory = tmp_path / "dflash2_zeng"
    directory.mkdir()
    for key in ("model.safetensors", "config.json"):
        (directory / key).write_bytes(key.encode())
        monkeypatch.setitem(rival.DFLASH2["zeng"], key, hashlib.sha256(key.encode()).hexdigest())
    spec = rival.dflash2_settings(tmp_path, "zeng", args.length)
    assert spec == {
        "model": str(directory),
        "method": "dflash",
        "num_speculative_tokens": 11,
        "quantization": "fp8",
    }
    args.draft_bf16 = True
    assert rival.selected(args)["draft_bf16"]
    assert rival.name_for(args) == "v_dflash2_zeng_11_bf16_head_nv4"
    assert "quantization" not in rival.dflash2_settings(tmp_path, "zeng", args.length, bf16=True)
    (directory / "config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed DFlash2 config.json"):
        rival.dflash2_settings(tmp_path, "zeng", 11)
    args.shared_head = True
    with pytest.raises(ValueError, match="DFlash2"):
        rival.selected(args)
    with pytest.raises(ValueError, match="DFlash2 checkpoint"):
        rival.selected(parser.parse_args([*base, "--draft-bf16"]))


@pytest.mark.parametrize(
    "variant, backend, scheduling",
    [("noasync", None, False), ("infer", "FLASHINFER", None), ("infer_sync", "FLASHINFER", False)],
)
def test_vllm_can_vary_attention_and_scheduling_independently(
    tmp_path, monkeypatch, variant, backend, scheduling
):
    import argparse
    import sys

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=dict, SamplingParams=dict))
    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    args = parser.parse_args(
        ["--path", str(tmp_path), "--out", str(tmp_path), "--variant", variant]
    )
    _, settings, model = rival.selected(args)
    assert rival.name_for(args).endswith("_" + variant)
    for record in (settings, model):
        assert record.get("attention_backend") == backend
        assert record.get("async_scheduling") is scheduling
        assert record["max_num_seqs"] == 1
        assert not record["enable_prefix_caching"]


def test_xpress_staging_keeps_the_checkpoint_and_binds_the_iteration_count(tmp_path, monkeypatch):
    import argparse
    import hashlib

    from benchmarks.nvfp4.comparison import xpress

    model = tmp_path / "xpress"
    model.mkdir()
    contents = b'{"xpress_num_passes":6,"block_size":16}'
    (model / "config.json").write_bytes(contents)
    (model / "model.safetensors").write_bytes(b"data")
    monkeypatch.setattr(xpress, "WEIGHTS", hashlib.sha256(b"data").hexdigest())
    monkeypatch.setattr(xpress, "CONFIG", hashlib.sha256(contents).hexdigest())
    assert xpress.stage(tmp_path, 6) == model
    stage = xpress.stage(tmp_path, 3)
    assert stage == xpress.stage(tmp_path, 3)
    assert (stage / "model.safetensors").samefile(model / "model.safetensors")
    assert (model / "config.json").read_bytes() == contents
    assert json.loads((stage / "config.json").read_bytes()) == {
        "xpress_num_passes": 3,
        "block_size": 16,
    }
    (stage / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="Stale"):
        xpress.stage(tmp_path, 3)
    (model / "model.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="weights"):
        xpress.stage(tmp_path, 6)
    parser = argparse.ArgumentParser()
    rival.arguments(parser)
    args = parser.parse_args(
        ["--path", str(tmp_path), "--out", str(tmp_path), "--xpress", "--xpress-passes", "3"]
    )
    assert rival.name_for(args) == "v_xpress_3p_256c_split_fp8"
    monkeypatch.setattr(rival, "load", lambda *pos, **opts: opts)
    assert rival.selected(args)["xpress_config"] == (3, 256, "split")
    args.length = 11
    with pytest.raises(ValueError, match="15 guesses"):
        rival.selected(args)
    args.xpress = False
    with pytest.raises(ValueError, match="tuning requires"):
        rival.selected(args)


def test_xpress_split_uses_the_existing_gemm_path_and_preserves_captured_storage():
    import torch

    from benchmarks.nvfp4.comparison import xpress

    class Head:
        def __init__(self):
            self._fused_buf = {}

        def process_weights_after_loading(self):
            self._fused_buf.update(wg_t=torch.tensor([[4, 5]]), wu_t=torch.tensor([[6, 7]]))

    module = SimpleNamespace(xpress_latent_pass=lambda **kw: kw)
    xpress.adapt(module, Head, "split")
    refiner = Head()
    refiner.process_weights_after_loading()
    combined = refiner._fused_buf["wgu_t"]
    assert combined.tolist() == [[4, 5, 6, 7]]
    combined.zero_()
    refiner.process_weights_after_loading()
    assert refiner._fused_buf["wgu_t"] is combined
    assert combined.tolist() == [[4, 5, 6, 7]]
    assert module.xpress_latent_pass() == {"kc": 128, "rc": 32, "do_mlp": False, "num_stages": 1}
    with pytest.raises(RuntimeError, match="fresh process"):
        xpress.adapt(module, Head, "small")


def test_xpress_fp8_restores_request_and_slot_axes_without_recomputing_logits():
    import torch

    from benchmarks.nvfp4.comparison import xpress

    class Model:
        def compute_draft_logits(self, hidden_states):
            return self.scores

    xpress.preserve_batch(Model)
    model = Model()
    hidden = torch.empty(2, 16, 5)
    model.scores = torch.arange(32 * 7).view(32, 7)
    batched = model.compute_draft_logits(hidden)
    assert batched.shape == (2, 16, 7)
    assert batched.data_ptr() == model.scores.data_ptr()
    assert torch.equal(batched[1, 3], model.scores[19])
    model.scores = batched
    assert model.compute_draft_logits(hidden) is batched

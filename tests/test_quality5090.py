"""CPU-only invariants for the supplementary scorer and post-freeze analysis."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.quality5090 import common, report, trace
from benchmarks.quality5090.edge import PROBES, causal_mask, validate_profiles
from benchmarks.quality5090.tensorrt_llm import hook


def test_same_ids_no_extra_special_tokens_or_offset(tmp_path, monkeypatch):
    ids = (
        np.arange(common.WINDOWS * common.LENGTH, dtype=np.int64).reshape(
            common.WINDOWS, common.LENGTH
        )
        % 128
    )
    np.save(tmp_path / "ids.npy", ids)
    with pytest.raises(ValueError, match="token IDs"):
        common.load_ids(tmp_path)
    monkeypatch.setattr(common, "IDS_SHA", common.array_sha(ids))
    checked = common.load_ids(tmp_path)
    assert common.PREFIX == 127
    assert common.START == 128 and common.ROWS == 896
    assert checked[:, common.START :].size == 261632
    ids[0, common.PREFIX] += 1
    np.save(tmp_path / "ids.npy", ids)
    with pytest.raises(ValueError, match="token IDs"):
        common.load_ids(tmp_path)


def test_metric_direction_dense_vs_selected(monkeypatch):
    monkeypatch.setattr(common, "VOCAB", 3)
    p = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.8, 0.1]])
    q = torch.tensor([[0.1, 0.7, 0.2], [0.1, 0.8, 0.1]])
    labels = torch.tensor([1, 1])
    picked = torch.tensor([0, 1])
    out = common.compare(p.log(), q.log(), labels, picked)
    assert out[0].item() == pytest.approx(-math.log(0.3 * 0.8) / 2)
    assert out[1].item() == pytest.approx(-math.log(0.7 * 0.8) / 2)
    assert out[2].item() == pytest.approx(
        (0.6 * math.log(6) + 0.3 * math.log(3 / 7) + 0.1 * math.log(0.5)) / 2
    )
    assert out[3:].tolist() == [1, 2, 1, 1, 2, 1]
    native = common.compare(p.log(), q.log(), labels)
    assert native[3:].tolist() == [1, 2, 2, 1, 1, 0]
    with pytest.raises(ValueError, match="complete"):
        common.compare(p.log(), q[:, :2].log(), labels)
    with pytest.raises(ValueError, match="decisions"):
        common.compare(p.log(), q.log(), labels, picked[:1])


@pytest.fixture
def tape(monkeypatch):
    monkeypatch.setattr(trace, "VOCAB", 3)
    return trace.Tape("cpu")


def test_trace_rejected_suffix_must_be_recomputed(tape):
    x = torch.arange(common.LENGTH) % 3
    tape.begin(x)
    positions = torch.arange(127, 1023)
    scores = torch.zeros(896, 3)
    tape.record(positions[:4], torch.tensor([1, 2, 1, 1]), scores[:4] - 4)
    # 129 was wrong but 130 matched by accident. Only recovering 129 is insufficient.
    tape.record(positions[2:3], x[129:130], scores[2:3])
    tape.record(positions[4:], x[131:1023], scores[4:])
    with pytest.raises(ValueError, match="missing target inputs"):
        tape.finish()
    tape.record(positions[2:], x[129:1023], scores[2:])
    with pytest.raises(ValueError, match="continuation"):
        tape.finish(x[128:].tolist())
    seen = tape.finish(x[127:].tolist())
    assert torch.equal(seen[:2], scores[:2] - 4)
    assert torch.equal(seen[2:], scores[2:])
    with pytest.raises(ValueError, match="missing target inputs"):
        tape.finish()


def test_tensorrt_forces_after_recording(tape):
    x = torch.arange(common.LENGTH) % 3
    tape.begin(x)

    def original(_worker, _ids, _p, _h, logits, *_args):
        return logits

    enabled = torch.tensor(False)
    run = hook(tape, enabled)(original)
    p = torch.arange(127, 143)
    scores = torch.arange(48).view(16, 3).float()
    args = (None, x[p], p[None], None, scores, SimpleNamespace(num_seqs=1), None, None)
    assert torch.equal(run(*args), scores)
    enabled.fill_(True)
    assert torch.equal(run(*args).argmax(1), x[p + 1])
    assert torch.equal(tape.logits[p], scores)
    assert torch.equal(tape.consumed[p], x[p])


def test_edge_mask_including_signed_bit_boundaries():
    mask = causal_mask(64, "cpu")
    assert mask.dtype == torch.int32 and mask.shape == (64, 2)
    for i, row in enumerate(mask.tolist()):
        value = (row[0] & 0xFFFFFFFF) | ((row[1] & 0xFFFFFFFF) << 32)
        assert value == (1 << (i + 1)) - 1


def test_edge_requires_live_prefill_and_verification_root_to_match():
    class Target:
        def forward(self, tokens, past=0):
            if not past:
                self.n = len(tokens)
                return torch.tensor([[0, 1, 0]])
            assert past == self.n
            assert tokens.shape == (64,) and tokens[0] == 1
            return torch.tensor([[0, 0, 1], [1, 0, 0]])

    ids = np.zeros((1, common.LENGTH), dtype=np.int64)
    replies = [[[1, 2, 2] for _ in PROBES]]
    seen = validate_profiles(Target(), ids, replies, device="cpu")
    assert seen["prefill_matches"] == seen["verify_root_matches"] == [1] * len(PROBES)
    assert seen["path_matches"] == [1] * len(PROBES)
    assert seen["path_decisions"] == [2] * len(PROBES)
    assert seen["path_at_maximum"] == seen["path_matches"]
    replies[0][0][1] = 1
    with pytest.raises(ValueError, match="Same-profile mismatch"):
        validate_profiles(Target(), ids, replies, device="cpu")

    class TiedTarget(Target):
        def forward(self, tokens, past=0):
            logits = super().forward(tokens, past)
            if past:
                logits[0, 1] = logits[0, 2]
            return logits

    ties = validate_profiles(TiedTarget(), ids, replies, device="cpu")
    assert ties["verify_root_matches"] == [1, 0, 0, 0]
    assert ties["verify_root_at_maximum"] == [1, 1, 1, 1]


def test_hook_restores_descriptor_on_error():
    class Example:
        @staticmethod
        def start():
            return 1

    with (
        pytest.raises(RuntimeError),
        trace.instrument(Example, "start", lambda _: staticmethod(lambda: 2)),
    ):
        assert Example().start() == 2
        raise RuntimeError
    assert Example().start() == 1


def test_fail_closed_on_different_head():
    frozen = common.lock()["family_settings"]["vllm"]["configuration"]
    observed = {**frozen, "model": "/local/" + frozen["model"]}
    common.verify_config("vllm", observed)
    observed["head_export"] = {**observed["head_export"], "format": "other"}
    with pytest.raises(ValueError, match="head_export"):
        common.verify_config("vllm", observed)


def test_published_measurements_distinguish_heads_and_frozen_fits():
    plan = common.lock()
    hashes = common.nvidia_shards("vllm")
    assert (
        hashes == common.nvidia_shards("sglang") == common.nvidia_shards("tensorrt_llm")
    )
    assert hashes[1] != common.nvidia_shards("torch_compile")[1]
    evidence = {"weights": {"a": hashes[0], "b": hashes[1]}}
    report.verify_evidence("vllm", evidence, plan)
    with pytest.raises(ValueError, match="weight shards"):
        report.verify_evidence("torch_compile", evidence, plan)
    model = {
        "width": 32,
        "shortlist_width": 256,
        "calibration": plan["fingerprints"]["calibration_sha"],
        "three_fit": plan["protocol"]["secondary_mlp"]["calibration_sha256"],
    }
    report.verify_evidence("dual3", model, plan)
    for other in ("fixed3", "minillm"):
        with pytest.raises(ValueError, match="three-bit fit"):
            report.verify_evidence(other, model, plan)
    assert report.distribution_source("sglang") == "runtime_trace"
    assert report.distribution_source("llama_cpp") == "runtime_verifier"
    assert report.distribution_source("tqllm") == "diagnostic_full_int8_mode"
    for name in report.OURS:
        assert report.distribution_source(name) == "diagnostic_full_fp16_head"


def test_validate_counts_and_finite_values():
    row = dict.fromkeys(common.FIELDS, 0)
    common.validate_row(row)
    for wrong in [
        {"nll": math.inf},
        {"kl_from_fp16": -0.3},
        {"dense_matches": 897},
        {"selected_matches": 2},
        {"fp16_correct": 1, "dense_matches": 896, "selected_matches": 896},
    ]:
        with pytest.raises(ValueError):
            common.validate_row({**row, **wrong})


def test_public_panel_preserves_reference_labels_and_failed_edge_probe():
    data = report.read(report.HERE / "windows.json")
    report.validate(data)
    families = data["families"]
    assert len(families) == 11
    edge = families["tensorrt_edge"]["evidence"]
    assert not edge["original_90pct_cross_profile_check_passed"]
    edge["original_90pct_cross_profile_check_passed"] = True
    with pytest.raises(ValueError, match="execution profiles"):
        report.validate(data)
    edge["original_90pct_cross_profile_check_passed"] = False
    families["sglang"]["evidence"]["top1_sha256"]["fp16"] = "0" * 64
    with pytest.raises(ValueError, match="hashes"):
        report.validate(data)


def test_published_summary_recomputes_from_windows_and_frozen_samples():
    published = report.read(report.HERE / "results.json")
    actual = report.report(report.read(report.HERE / "windows.json"), report.EVIDENCE)
    assert report.same_results(published, actual)
    assert len(actual["panel"]) == 12 and actual["labels"] == 261632
    for family, row in actual["panel"].items():
        summary = row["wikitext"]
        assert summary["native_ppl_kl_available"] == (family not in report.DENSE_CHECK)
        assert summary["live_speculative_trace"] == (family in report.TRACE)
        assert summary["ppl_kl_source"] == report.distribution_source(family)


def test_paired_window_uncertainty_handles_ties_and_logarithms():
    weights = report.resamples(4)
    assert weights.shape == (10001, 4)
    assert np.allclose(weights.sum(1), 1)
    cols = {
        "nll": np.log([1, 4, 1, 4]),
        "kl_from_fp16": [0.1] * 4,
        "selected_correct": [448] * 4,
        "selected_matches": [672] * 4,
    }
    a = report.vector(cols, weights)
    b = report.vector({**cols, "nll": cols["nll"] + math.log(2)}, weights)
    assert math.exp(a["nll"][0]) == pytest.approx(2)
    assert a["accuracy"][0] == pytest.approx(50)
    assert a["agreement"][0] == pytest.approx(75)
    diff = report.paired(a, b)
    assert diff["ppl_change_pct"]["value"] == pytest.approx(-50)
    assert diff["ppl_change_pct"]["paired_window_95"] == pytest.approx([-50, -50])
    assert diff["accuracy_delta_pp"]["paired_window_95"] == [0, 0]


def test_generation_uses_only_timed_requests_and_each_engines_outputs(monkeypatch):
    timed = ["fresh_instructions", "fresh_math"]
    names = {"reference": "reference", "minillm": "primary"}
    control = {"vllm": "external"}
    groups = [*timed, "extra_math"]
    plan = {
        "candidate": "primary",
        "families": control,
        "protocol": {
            "held_out_timing": timed,
            "inputs": {k: {"count": 1} for k in groups},
        },
    }
    monkeypatch.setattr(report, "lock", lambda: plan)

    def table(extra):
        policies = {**names, **extra}
        result = {"timed": timed, "policies": policies, "groups": {}}
        for key in groups:
            family = {}
            for name in policies:
                family[name] = {
                    "visible": [
                        512 if key not in timed else 2 if name == "vllm" else 6
                    ],
                    "passed": [int(key != "fresh_math")],
                    "answer": [int(name != "reference")],
                    "capped": [int(key not in timed)],
                }
                if key in timed:
                    family[name]["wall_ms"] = [10.0]
            result["groups"][key] = {
                "requests": 1,
                "prompt_tokens": [4],
                "by_family": family,
            }
        return result

    def rate(label, base, external):
        return {
            "candidate_" + label + "_s": base,
            "competitors": {"external": external},
            "speedup": base / external,
            "speedup_95_reselecting_fastest": [base / external] * 2,
        }

    panel = {
        "rivals": control,
        "holdout_sha256": common.LOCK_SHA,
        "paired_measurements": table({"dual3": "dual3", "fixed3": "fixed3"}),
        "cohorts": {
            "all": {
                k: {
                    "visible": rate("tokens", 600, 200),
                    "successful": rate("correct", 50, 50),
                }
                for k in ("primary", "dual3", "fixed3")
            }
        },
    }
    first = table(control)
    result, lead = report.generation(first, panel)
    assert lead == "vllm"
    assert result["dual3"]["tokens_s"] == 600 and result["vllm"]["tokens_s"] == 200
    assert result["minillm"]["correct_s"] == 50
    assert result["fixed3"]["math_passed"] == 1
    assert result["reference"]["fp16_identical_replies"] == 3
    first["groups"]["extra_math"]["by_family"]["vllm"]["wall_ms"] = [10.0]
    with pytest.raises(ValueError, match="timing"):
        report.generation(first, panel)

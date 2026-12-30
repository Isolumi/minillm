"""Check the independent prompt, body and vocabulary switches in the verifier study."""

import copy

import pytest
import torch

from benchmarks.forktree.engine import Prototype
from benchmarks.nvfp4.diagnostics import verifier
from benchmarks.nvfp4.engine import Engine


def test_regular_engines_keep_their_own_output_layer(monkeypatch):
    p = object.__new__(Engine)
    monkeypatch.setattr(Prototype, "_verify_scores", lambda self, x: ("fp8", x))
    p._score = lambda x: ("nvfp4", x)
    p.target4 = False
    assert p._verify_scores(1) == ("fp8", 1)
    p.target4 = True
    assert p._verify_scores(2) == ("nvfp4", 2)


@pytest.mark.parametrize("fp4", [True, False])
def test_dense_score_only_affects_decode(fp4):
    p = object.__new__(verifier.Crossed)
    p._score = lambda x: torch.full((len(x),), 9)
    p.head = torch.tensor([[1.0, -2.0], [0.0, -0.5], [0.0, 1.0]])
    p.target4 = fp4
    rows = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    assert p._verify_scores(rows).tolist() == [9, 9]
    p.exhaustive = True
    assert p._verify_scores(rows).tolist() == [0, 2]
    assert p._score(rows).tolist() == [9, 9]


def test_crossed_runners_share_the_reference_prompt_and_proposal(monkeypatch):
    p = object.__new__(verifier.Crossed)
    p.target4 = True
    p.prompt_graphs, p.spine, p.search = object(), object(), object()
    recorded = []
    p.capture = lambda **kwargs: recorded.append(kwargs)
    monkeypatch.setattr(verifier, "variant", lambda *args: p)
    runners = verifier.mixed(None, None, None)
    assert runners["sender4"] is p
    assert len(set(map(id, runners.values()))) == 4
    assert recorded == [{"search": p.search, "ordered": True, "fast_context": True}] * 3
    for name, candidate in runners.items():
        assert candidate.prompt_graphs is p.prompt_graphs and candidate.spine is p.spine
        cfg = verifier.settings(name)
        assert candidate.target4 == (cfg["decode"] == "NVFP4")
        assert candidate.exhaustive == (cfg["decode_head"] == "dense FP16")
        assert cfg["first_token"] == "shortlist"
    assert verifier.settings("halfspine")["first_token"] == "dense FP16"


def test_prompt_audit_handles_immediate_stops_and_rejects_changed_first_token():
    rows = [
        {"index": 1, "output_ids": [], "terminal_id": 11},
        {"index": 7, "output_ids": [12], "terminal_id": None},
    ]
    tracks = {k: copy.deepcopy(rows) for k in verifier.CONDITIONS}
    trial = {"group": {"rows": tracks}}
    tracks["dense4"][1]["output_ids"].append(7)
    verifier.check_first(trial)
    tracks["dense8"][0]["terminal_id"] = 22
    with pytest.raises(ValueError, match="first token"):
        verifier.check_first(trial)
    del tracks["dense8"]
    with pytest.raises(ValueError, match="Incomplete"):
        verifier.check_first(trial)

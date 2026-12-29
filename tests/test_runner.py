from types import SimpleNamespace

import pytest
import torch

from minillm.model import validate_qwen3
from minillm.runner import ContextLimitExceeded, Runner


class Sequence:
    def reset(self):
        self.calls = []

    def forward(self, ids):
        self.calls.append(ids)
        return torch.tensor([0, 2, 1]) if len(self.calls) == 1 else torch.tensor([0, 1, 2])


def test_prefill_decode_eos_and_request_isolation():
    runner = Runner(Sequence(), capacity=8, eos_ids=[2, 3])
    marks = []
    assert runner.generate([7, 8], 5, marks) == [1, 2]
    assert runner.model.calls == [[7, 8], [1]]
    assert len(marks) == 2 and marks[1] >= marks[0]
    assert runner.generate([9], 1) == [1]
    assert runner.model.calls == [[9]]


def test_limit_without_end_token_and_exact_capacity():
    runner = Runner(Sequence(), 4, [])
    assert runner.generate([7, 8], 2) == [1, 2]
    assert runner.model.calls == [[7, 8], [1]]
    with pytest.raises(ContextLimitExceeded):
        runner.generate([7, 8], 3)
    with pytest.raises(ValueError):
        runner.generate([], 1)
    with pytest.raises(ValueError):
        runner.generate([7], 0)


def test_invalid_checkpoint_or_budget():
    with pytest.raises(ValueError, match="MINILLM_BACKEND"):
        validate_qwen3(SimpleNamespace(model_type="llama"))
    checkpoint = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
    for size in (0, 33):
        with pytest.raises(ValueError, match="capacity"):
            Runner.from_checkpoint(checkpoint, capacity=size)

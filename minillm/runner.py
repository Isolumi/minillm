"""One greedy generation loop for the HTTP server, examples and benchmarks."""
import time

import torch

from minillm.model import Qwen3, TransformersModel, load_checkpoint
from minillm.tokenizer import DEFAULT_MODEL

DEFAULT_CAPACITY = 4096


class ContextLimitExceeded(ValueError):
    pass


class Runner:
    def __init__(self, model, capacity, eos_ids):
        self.model = model
        self.capacity = capacity
        self.eos_ids = frozenset(eos_ids)

    @classmethod
    def from_pretrained(cls, model_path=DEFAULT_MODEL, *, capacity=None, backend="minillm", rmsnorm=None):
        checkpoint = load_checkpoint(model_path, backend=backend)
        return cls.from_checkpoint(checkpoint, capacity=capacity, backend=backend, rmsnorm=rmsnorm)

    @classmethod
    def from_checkpoint(cls, checkpoint, *, capacity=None, backend="minillm", rmsnorm=None):
        maximum = checkpoint.config.max_position_embeddings
        if capacity is None:
            capacity = min(DEFAULT_CAPACITY, maximum) if backend == "minillm" else maximum
        if not 1 <= capacity <= maximum:
            raise ValueError(f"Context capacity must be between 1 and {maximum}")
        if backend == "minillm":
            model = Qwen3(checkpoint.state_dict(), capacity, rmsnorm=rmsnorm)
        elif backend == "transformers":
            model = TransformersModel(checkpoint)
        else:
            raise ValueError(f"Unknown backend {backend!r}")
        eos = checkpoint.generation_config.eos_token_id
        return cls(model, capacity, [eos] if isinstance(eos, int) else eos or [])

    @torch.inference_mode()
    def generate(self, prompt, limit, times=None):
        if not prompt or limit < 1:
            raise ValueError("Expected a nonempty prompt and a positive output limit")
        if len(prompt) + limit > self.capacity:
            raise ContextLimitExceeded("Prompt and output exceed the configured capacity")
        self.model.reset()
        output = []
        for _ in range(limit):
            logits = self.model.forward(prompt if not output else output[-1:])
            token = logits.argmax().item()
            output.append(token)
            if times is not None:
                times.append(time.perf_counter())
            if token in self.eos_ids:
                break
        return output

"""Serialize requests that share one set of per-layer KV buffers."""
import threading
from dataclasses import dataclass
from typing import Literal

from minillm.runner import ContextLimitExceeded, Runner
from minillm.tokenizer import DEFAULT_MODEL, encode, tokenizer

__all__ = ["ContextLimitExceeded", "GenerationResult", "InferenceEngine"]


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: Literal["stop", "length"]


class InferenceEngine:
    def __init__(self, model_path=DEFAULT_MODEL, *, backend="minillm", capacity=None):
        if backend == "nvfp4":
            # Keep the SM120 dependencies and native artifacts opt-in.
            from benchmarks.nvfp4.runtime import NVFP4Runner

            self.runner = NVFP4Runner.from_pretrained(model_path, capacity=capacity)
        else:
            self.runner = Runner.from_pretrained(model_path, backend=backend, capacity=capacity)
        self.tokenizer = tokenizer(model_path)
        self._lock = threading.Lock()

    def close(self):
        with self._lock:
            if hasattr(self.runner, "close"):
                self.runner.close()

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> GenerationResult:
        with self._lock:
            prompt = encode(self.tokenizer, messages)
            ids = self.runner.generate(prompt, max_new_tokens)
            return GenerationResult(
                text=self.tokenizer.decode(ids, skip_special_tokens=True),
                prompt_tokens=len(prompt),
                completion_tokens=len(ids),
                finish_reason="stop" if ids[-1] in self.runner.eos_ids else "length",
            )

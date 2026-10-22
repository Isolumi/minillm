import threading
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
)


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: Literal["stop", "length"]


class ContextLimitExceeded(Exception):
    pass


class InferenceEngine:
    def __init__(self, model_path: str):
        if not torch.cuda.is_available():
            raise RuntimeError("where cuda :(")

        self.device = torch.device("cuda")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float16,
        ).to(self.device)
        self.model.eval()

        self.context_limit = self.model.config.max_position_embeddings

        self._lock = threading.Lock()

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
    ) -> GenerationResult:
        with self._lock, torch.inference_mode():
            return self._generate_locked(messages, max_new_tokens)

    def _generate_locked(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
    ) -> GenerationResult:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.device)

        prompt_length = inputs.input_ids.shape[-1]
        if prompt_length + max_new_tokens > self.context_limit:
            raise ContextLimitExceeded("convo too long")

        cache = DynamicCache(config=self.model.config)
        eos = self.model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])

        # prefill
        output = self.model(
            input_ids=inputs.input_ids,
            position_ids=torch.arange(
                prompt_length, device=self.device
            ).unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
            logits_to_keep=1,
        )

        generated_ids: list[int] = []
        finish_reason = "length"

        for step in range(max_new_tokens):
            # autoregressive generation
            token_id = int(output.logits[0, -1].argmax().item())
            generated_ids.append(token_id)

            if token_id in eos_ids:
                finish_reason = "stop"
                break

            if step + 1 == max_new_tokens:
                break

            # decode: only process new tokens, earlier tokens stay in cache
            output = self.model(
                input_ids=torch.tensor([[token_id]], device=self.device),
                position_ids=torch.tensor(
                    [[prompt_length + step]], device=self.device
                ),
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )

        return GenerationResult(
            text=self.tokenizer.decode(
                generated_ids, skip_special_tokens=True
            ),
            prompt_tokens=prompt_length,
            completion_tokens=len(generated_ids),
            finish_reason=finish_reason,
        )
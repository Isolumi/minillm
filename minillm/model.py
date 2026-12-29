"""FP16 Qwen3-8B forward pass for one sequence."""
import os

import torch
import torch.nn.functional as F

from minillm.attention import HEAD, KV_HEADS, THETA, WIDTH, angles, attend, project, rotate
from minillm.kv_cache import ContiguousKVCache
from minillm.layers import get_norm, mlp
from minillm.tokenizer import DEFAULT_MODEL


def load_checkpoint(model_path=DEFAULT_MODEL, *, backend="minillm"):
    from transformers import AutoConfig, AutoModelForCausalLM

    if backend not in ("minillm", "transformers"):
        raise ValueError("Expected backend 'minillm' or 'transformers'")
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if backend == "minillm":
        validate_qwen3(config)
    if not torch.cuda.is_available():
        raise RuntimeError("MiniLLM requires a CUDA GPU")
    return AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float16, config=config,
        **({"attn_implementation": "sdpa"} if backend == "minillm" else {}),
    ).eval().to("cuda")


def validate_qwen3(config):
    # The custom implementation assumes these shapes and the unscaled rotary table.
    expected = dict(
        model_type="qwen3", hidden_size=WIDTH, num_hidden_layers=36,
        num_attention_heads=32, num_key_value_heads=KV_HEADS, head_dim=HEAD,
        intermediate_size=12288, vocab_size=151936, hidden_act="silu",
        rms_norm_eps=1e-6, attention_bias=False, use_sliding_window=False,
    )
    rope = getattr(config, "rope_parameters", None) or {}
    if (any(getattr(config, k, None) != v for k, v in expected.items())
            or rope.get("rope_theta") != THETA or rope.get("rope_type") != "default"):
        raise ValueError("Expected Qwen3-8B. For other models set MINILLM_BACKEND=transformers.")


def select_rmsnorm(device, override=None):
    if override is not None:
        return override
    if "MINILLM_RMSNORM" in os.environ:
        return os.environ["MINILLM_RMSNORM"]
    # Only use the tuned kernel by default on the measured architecture.
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0):
        return "triton"
    return "eager"


class Qwen3:
    def __init__(self, weights, capacity, *, rmsnorm=None):
        self.embedding = weights["model.embed_tokens.weight"]
        self.rmsnorm = select_rmsnorm(self.embedding.device, rmsnorm)
        self.normalize = get_norm(self.rmsnorm)
        self.final_norm = weights["model.norm.weight"]
        self.head = weights["lm_head.weight"]
        self.layers = []
        self.caches = []
        for i in range(36):
            prefix = f"model.layers.{i}."
            layer = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
            attention = {k.removeprefix("self_attn."): v for k, v in layer.items()
                         if k.startswith("self_attn.")}
            self.layers.append((layer, attention))
            self.caches.append(ContiguousKVCache(
                capacity, KV_HEADS, HEAD, device=self.embedding.device, dtype=self.embedding.dtype,
            ))

    def reset(self):
        for cache in self.caches:
            cache.reset()

    def forward(self, ids):
        start = self.caches[0].length
        device = self.embedding.device
        pos = torch.arange(start, start + len(ids), device=device)
        x = F.embedding(torch.tensor([ids], device=device), self.embedding)
        rotation = angles(pos, x.dtype)
        for (w, sa), cache in zip(self.layers, self.caches, strict=True):
            a = self.normalize(x, w["input_layernorm.weight"])
            q, k, v = project(a, sa, self.normalize)
            heads = attend(rotate(q, rotation), rotate(k, rotation), v, cache)
            x = x + F.linear(heads.flatten(2), sa["o_proj.weight"])
            h = self.normalize(x, w["post_attention_layernorm.weight"])
            x = x + mlp(h, w)
        last = self.normalize(x[:, -1], self.final_norm)
        return F.linear(last, self.head)[0]


class TransformersModel:
    """Optional fallback for checkpoints outside the custom Qwen3 implementation."""

    def __init__(self, model):
        self.model = model

    def reset(self):
        from transformers import DynamicCache

        self.cache = DynamicCache(config=self.model.config)

    def forward(self, ids):
        return self.model(
            input_ids=torch.tensor([ids], device=self.model.device),
            past_key_values=self.cache, use_cache=True, return_dict=True, logits_to_keep=1,
        ).logits[0, -1]

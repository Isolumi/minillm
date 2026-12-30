"""Use vLLM's XPress refiner with launch shapes that fit on SM120.

The benchmark starts a fresh interpreter per configuration. Change only its
in-memory dispatch, never the installed vLLM package or the draft checkpoint.
"""

import hashlib
import json
from functools import partial

SOURCE = "UIUC-SSAIL/Qwen3-8B-XPress-b16"
REVISION = "278146509737924005a8e15d64787a32b27bb7ad"
CONFIG = "1d380d912bde24a459ac611a877037e803fae458679b09c10590cbd91e3be877"
WEIGHTS = "f273f64a25b5cbf85aba98104b6e7685ac50095c7be0311f2d4b20b11929b584"
TILES = {
    "small": {"kc": 64, "ht": 32, "do_mlp": True, "num_stages": 1},
    "split": {"kc": 128, "rc": 32, "do_mlp": False, "num_stages": 1},
}


def stage(path, passes):
    """Keep the release config and weights intact. Vary just the Jacobi iteration count."""
    source = path / "xpress"
    raw = (source / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG:
        raise ValueError("Changed XPress configuration")
    weights = source / "model.safetensors"
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Changed XPress weights")
    if not 1 <= passes <= 15:
        raise ValueError("Expected 1 through 15 Jacobi passes")
    config = json.loads(raw)
    if passes == config["xpress_num_passes"]:
        return source
    config["xpress_num_passes"] = passes
    directory = path / f"xpress_{passes}"
    target, link = directory / "config.json", directory / weights.name
    if not directory.exists():
        directory.mkdir()
        link.symlink_to(weights.resolve())
        with target.open("x") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
    if json.loads(target.read_bytes()) != config or not link.samefile(weights):
        raise ValueError("Stale XPress iteration directory")
    return directory


def adapt(kernels, head, tile):
    """Select the existing fused or separate GEMM path before loading a vLLM model."""
    import torch

    if getattr(kernels, "_minillm_xpress", None):
        raise RuntimeError("Start a fresh process for each XPress configuration")
    options = TILES[tile]
    if not options["do_mlp"]:
        # vLLM 0.36 builds the stacked gate/up matrix only for ROCm by
        # default. Its separate MLP path needs the same layout on CUDA.
        original = head.process_weights_after_loading

        def finish(self):
            original(self)
            buf = self._fused_buf
            pair = torch.cat((buf["wg_t"], buf["wu_t"]), dim=1)
            if "wgu_t" in buf:
                buf["wgu_t"].copy_(pair)
            else:
                buf["wgu_t"] = pair

        head.process_weights_after_loading = finish
    kernels.xpress_latent_pass = partial(kernels.xpress_latent_pass, **options)
    kernels._minillm_xpress = tile


def preserve_batch(model):
    """Restore the request and slot axes flattened by vLLM's FP8 LM head."""
    project = model.compute_draft_logits

    def batched(self, hidden_states):
        scores = project(self, hidden_states)
        if hidden_states.ndim == 3 and scores.ndim == 2:
            return scores.view(*hidden_states.shape[:-1], scores.shape[-1])
        return scores

    model.compute_draft_logits = batched


def setup(path, passes, candidates, tile, *, bf16):
    from vllm.model_executor.models.qwen3_xpress import Qwen3XPressForCausalLM, XPressRefinerHead
    from vllm.v1.worker.gpu.spec_decode.xpress import kernels

    directory = stage(path, passes)
    adapt(kernels, XPressRefinerHead, tile)
    preserve_batch(Qwen3XPressForCausalLM)
    spec = {
        "method": "dflash",
        "model": str(directory),
        "num_speculative_tokens": 15,
        "xpress_topc": candidates,
    }
    if not bf16:
        spec["quantization"] = "fp8"
    return spec

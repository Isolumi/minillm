"""Observe TensorRT-LLM's live DFlash target at the sampler boundary."""

import argparse
import json
import os
from pathlib import Path

import torch

from benchmarks.nvfp4.comparison import servers

from .common import (
    LENGTH,
    PREFIX,
    Evaluation,
    check_nvidia,
    check_runtime,
    verify_config,
)
from .trace import Tape, instrument


def hook(tape, enabled):
    def wrap(original):
        def forward(
            self,
            input_ids,
            position_ids,
            hidden_states,
            logits,
            attn_metadata,
            spec_metadata,
            draft_model,
            resource_manager=None,
        ):
            # The wrapper runs during capture as well as eager prefill. All tensor
            # addresses stay fixed on graph replay. Never replace a model weight.
            if logits is not None and attn_metadata.num_seqs == 1:
                n = logits.shape[0]
                ids = input_ids.flatten()[-n:]
                pos = position_ids.flatten()[-n:].long()
                # Profile/capture batches may contain synthetic out-of-range IDs.
                # Any such row on a live request fails the tape's input checks.
                pos = pos.clamp(0, len(tape.consumed) - 1)
                tape.record(pos, ids, logits)
                wanted = tape.expected.index_select(0, pos + 1)
                forced = torch.zeros_like(logits).scatter_(1, wanted[:, None], 1.0)
                logits = torch.where(enabled, forced, logits)
            return original(
                self,
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager,
            )

        return forward

    return wrap


@torch.no_grad()
def run(args):
    # The engine's sampling buffers are updated by a separate executor thread.
    # They must remain ordinary tensors when the model is constructed.
    os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    from tensorrt_llm import SamplingParams
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    check_runtime("tensorrt_llm")
    job = Evaluation(
        args.out,
        "tensorrt_llm",
        "runtime_trace",
        {
            "trace": "DFlash worker records the unmodified target logits for each position before forcing the next ID. Rejected suffixes are overwritten by later causal passes.",
            "head": "NVFP4",
            "draft": "zeng",
            "graph_observer": True,
            "weights": check_nvidia(
                servers.checkpoint(args.path, "nv4"), "tensorrt_llm"
            ),
        },
    )
    tape = Tape()
    enabled = torch.zeros((), device="cuda", dtype=torch.bool)
    with instrument(DFlashWorker, "_forward_impl", hook(tape, enabled)):
        _, config, _, model = servers.tensorrt(
            args.path.resolve(), 15, head="nv4", dflash="zeng"
        )
        try:
            export = servers.checkpoint(args.path, "nv4") / "head.json"
            config["head_export"] = json.loads(export.read_bytes())
            verify_config("tensorrt_llm", config, keys=config)
            params = SamplingParams(
                max_tokens=LENGTH - PREFIX,
                temperature=0.0,
                top_k=1,
                seed=0,
                end_id=servers.rival.STOP[0],
                pad_id=servers.rival.STOP[1],
                stop_token_ids=servers.rival.STOP[1:],
                detokenize=False,
            )
            enabled.fill_(True)
            for i, window in enumerate(job.ids):
                tape.begin(window)
                prompt = window[:PREFIX].tolist()
                result = model.generate(
                    inputs=prompt, sampling_params=params, use_tqdm=False
                )
                if isinstance(result, list):
                    (result,) = result
                if list(result.prompt_token_ids) != prompt or getattr(
                    result, "cached_tokens", 0
                ):
                    raise ValueError("Unexpected cache reuse or changed prompt")
                logits = tape.finish(result.outputs[0].token_ids)
                job.accept(i, logits)
            job.finish()
        finally:
            model.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())

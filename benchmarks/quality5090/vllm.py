"""vLLM's native trace replay leaves the XPress proposer and target forward live."""

import argparse
import os

import torch

from benchmarks.nvfp4.comparison import rival

from .common import (
    LENGTH,
    PREFIX,
    Evaluation,
    check_nvidia,
    check_runtime,
    lock,
    verify_config,
)
from .trace import Tape, instrument


@torch.inference_mode()
def run(args):
    frozen = check_runtime("vllm")
    weights = check_nvidia(args.path / frozen["model"], "vllm")
    if rival.name_for(args) != lock()["families"]["vllm"]:
        raise ValueError("Unexpected vLLM configuration")
    generate, config, model = rival.selected(
        args, trace=True, limits=(LENGTH - PREFIX,)
    )
    if (
        not config.pop("enable_trace_replay")
        or os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] != "0"
    ):
        raise ValueError("Expected local vLLM trace replay")
    verify_config("vllm", config)
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    job = Evaluation(
        args.out,
        "vllm",
        "runtime_trace",
        {
            "trace": "Native trace_decode_token_ids with 127 context tokens. Observe raw target logits before the trace sampler.",
            "weights": weights,
        },
    )
    tape = Tape()

    def wrap(original):
        def sample(worker, hidden_states, input_batch, grammar_output):
            def observe(project):
                def compute(hidden):
                    logits = project(hidden)
                    slots = input_batch.logits_indices
                    p = input_batch.positions[slots]
                    x = input_batch.input_ids[slots]
                    tape.record(p, x, logits)
                    return logits

                return compute

            with instrument(worker.model_state, "compute_sample_logits", observe):
                return original(worker, hidden_states, input_batch, grammar_output)

        return sample

    with instrument(GPUModelRunner, "sample", wrap):
        for i, window in enumerate(job.ids):
            tape.begin(window)
            prompt = window[:PREFIX].tolist()
            trace = window[PREFIX:].tolist()
            ids, _ = generate(prompt, len(trace), decisions=trace)
            logits = tape.finish(ids)
            job.accept(i, logits)
    job.finish()
    del model


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    rival.arguments(cli)
    run(cli.parse_args())

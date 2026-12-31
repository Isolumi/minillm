"""Capture EXL3 target logits during DFlash verification and replay the known IDs."""

import argparse
from pathlib import Path

import torch

from benchmarks.nvfp4.comparison import exl

from .common import LENGTH, PREFIX, Evaluation, check_runtime, lock, verify_config
from .trace import Tape, instrument


@torch.inference_mode()
def run(args):
    check_runtime("exllamav3")
    args.bits = 3
    args.length = 15
    args.dynamic = False
    args.sparse = 0
    args.groups = []
    tape = Tape()
    target = None

    def keep(build):
        def loader(path):
            nonlocal target
            model, cache, config = build(path)
            if path == args.model:
                target = model
            return model, cache, config

        return loader

    def observe(original):
        def forward(input_ids, params=None):
            # The generator calls preprocess() separately on earlier prompt rows.
            if params is None or not tape.active:
                return original(input_ids, params)
            lengths = params["cache_seqlens"].reshape(-1)
            if len(lengths) != 1 or input_ids.shape[0] != 1:
                raise ValueError("Expected one EXL3 sequence")
            pos = (
                torch.arange(input_ids.shape[1], device="cuda")
                + lengths.to("cuda").long()
            )
            x = input_ids.cuda()
            logits = original(input_ids, params)
            tape.record(pos, x, logits[0])
            wanted = tape.expected[pos + 1]
            return torch.zeros_like(logits).scatter_(2, wanted[None, :, None], 1.0)

        return forward

    def replay(_args, name, generate, settings, _env):
        if name != lock()["families"]["exllamav3"] or target is None:
            raise ValueError("Wrong EXL3 target")
        verify_config("exllamav3", settings)
        job = Evaluation(
            args.out,
            "exllamav3",
            "runtime_trace",
            {
                "trace": "Live EXL3 model forward with DFlash verification. Force reference tokens only after copying unaltered logits.",
                "weights": exl.REVISIONS[3][2],
            },
        )
        with instrument(target, "forward", observe):
            for i, window in enumerate(job.ids):
                tape.begin(window)
                ids, _ = generate(window[:PREFIX].tolist(), LENGTH - PREFIX)
                job.accept(i, tape.finish(ids))
        job.finish()

    with instrument(exl, "build", keep), instrument(exl, "record", lambda _: replay):
        exl.run(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "draft", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())

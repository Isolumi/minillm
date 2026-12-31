"""Use the frozen torch.compile target, KV cache and FP8 head in contiguous verify mode."""

import argparse
from pathlib import Path
from types import FunctionType, MethodType

import torch

from benchmarks.nvfp4.comparison import torchchain as chain

from .common import LENGTH, PREFIX, Evaluation, check_nvidia, check_runtime


@torch.inference_mode()
def run(args):
    frozen = check_runtime("torch_compile")
    args.head, args.topk, args.prompt = (
        frozen["head"],
        frozen["topk"],
        frozen["prompt_compiled"],
    )
    if (args.head, args.topk, args.prompt) != ("fp8", 512, True):
        raise ValueError("Expected the compiled FP8-head configuration")
    torch.manual_seed(5090)
    torch._dynamo.config.recompile_limit = 20
    model = chain.Runner(args)
    model.capture()
    job = Evaluation(
        args.out,
        "torch_compile",
        "runtime_verifier",
        {
            "trace": "Runner.verify with the exact compiled layers, physical 16-row KV and head path. Collect the score tensor immediately before argmax.",
            "head": args.head,
            "topk": args.topk,
            "width": 16,
            "weights": check_nvidia(args.path / "nv_kv16", "torch_compile"),
        },
    )
    captured = []

    def score(x, w):
        y = chain.project(x, w)
        if w is model.head and len(x) == 16:
            captured.append(y.clone())
        return y

    # Only observe the uncompiled output head. Leave layer()'s globals intact
    # to avoid invalidating any torch.compile guards in the frozen model.
    fn = chain.Runner.score
    observed = FunctionType(fn.__code__, dict(fn.__globals__, project=score))
    model.score = MethodType(observed, model)
    for i, window in enumerate(job.ids):
        captured.clear()
        model.prefill(window[:PREFIX].tolist())
        tokens = torch.as_tensor(window, device="cuda")
        chosen = []
        for j in range(PREFIX, LENGTH - 1, 16):
            rot = [r.index_select(0, model.pos) for r in model.rot]
            chosen.append(model.verify(tokens[j : j + 16], rot))
            model.pos.add_(16)
            model.starts[1][1:].add_(16)
        logits = torch.cat(captured)
        picks = torch.cat(chosen)
        if not torch.equal(logits.argmax(-1), picks):
            raise ValueError("Output head changed the selected token")
        job.accept(i, logits, picks)
    job.finish()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(options)

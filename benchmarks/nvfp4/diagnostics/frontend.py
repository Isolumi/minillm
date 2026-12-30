"""Time the existing CPU request path separately using fixed prompts and completed replies.

Use as a standalone process. No server socket or GPU work. Payload validation,
chat formatting, tokenization, decoding and response serialization are included.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import REQUEST
from benchmarks.nvfp4.comparison.protocol import sequence
from minillm.runner import Runner
from minillm.schemas import CreateResponseRequest
from minillm.tokenizer import DEFAULT_MODEL, encode, format_chat


class Playback:
    eos_ids = frozenset(REQUEST["stop_ids"])

    def generate(self, prompt, limit):
        if prompt != self.prompt or limit != self.limit:
            raise ValueError("Chat formatting or budget changed")
        return self.outputs


def reconstruct(tok, ids):
    prefix, tail = format_chat(tok, "<QWEN_USER_TEXT>").split("<QWEN_USER_TEXT>")
    full = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not full.startswith(prefix) or not full.endswith(tail):
        raise ValueError("Expected one user turn")
    raw = full[len(prefix) : -len(tail)]
    if encode(tok, raw) != ids:
        raise ValueError("Prompt does not round-trip")
    return raw


def time_group(app, runner, cases, batch, policy):
    if batch["input_sha"] != digest(cases):
        raise ValueError("Inputs changed")
    tok = app.engine.tokenizer
    records = []
    cap = batch["limit"]
    for c, r in zip(cases, batch["rows"][policy], strict=True):
        if c["index"] != r["index"]:
            raise ValueError("Wrong trial ordering")
        raw = reconstruct(tok, c["prompt"])
        payload = json.dumps(
            {"model": app.MODEL_NAME, "input": raw, "max_output_tokens": cap, "store": False}
        ).encode()
        records.append((payload, c["prompt"], sequence(r), r["total_ms"]))

    def run():
        samples = []
        for data, prompt, outputs, _ in records:
            runner.prompt, runner.outputs, runner.limit = prompt, outputs, cap
            start = time.perf_counter_ns()
            body = app.create_response(CreateResponseRequest.model_validate_json(data))
            body.model_dump_json()
            samples.append((time.perf_counter_ns() - start) / 1e6)
            if (body.usage.input_tokens, body.usage.output_tokens) != (
                len(runner.prompt),
                len(runner.outputs),
            ):
                raise ValueError("Mismatched token counts")
        return samples

    run()
    rows = list(zip(*(run() for _ in range(7)), strict=True))
    times = [statistics.median(t) for t in rows]
    t = sum(times)
    return {
        "requests": len(times),
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": statistics.quantiles(times, n=20)[18],
        "cpu_ms": t,
        "trial_ms": sum(r[-1] for r in records),
    }


def main(args):
    runner = Playback()
    if "minillm.server" in sys.modules:
        raise ValueError("Run the frontend diagnostic in its own process")
    with (
        patch.object(Runner, "from_pretrained", return_value=runner),
        patch.dict(os.environ, MINILLM_MODEL_PATH=str(DEFAULT_MODEL), MINILLM_BACKEND="minillm"),
    ):
        from minillm import server
    data = cases(args.fork, DEFAULT_MODEL)
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    groups = {
        g: time_group(server, runner, data[g], b, args.policy) for g, b in trial["groups"].items()
    }
    out = {
        "policy": args.policy,
        "trial_sha": hashlib.sha256(raw).hexdigest(),
        "groups": groups,
        "scope": "Median of seven CPU runs per request through JSON validation, chat template, tokenizer, in-process handler and serialization. Saved IDs replace generation. No HTTP, transport or response storage.",
    }
    print(groups)
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("trial", "out", "fork"):
        cli.add_argument("--" + item, type=Path, required=True)
    cli.add_argument("--policy", required=True)
    main(cli.parse_args())

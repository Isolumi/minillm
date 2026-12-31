"""Time one warm HTTP connection to the existing Responses API with a live experimental runner."""

import hashlib
import json
import os
import socket
import statistics
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import torch
import uvicorn

from benchmarks.forktree.data import cases
from benchmarks.forktree.native import CONTEXT
from minillm.runner import Runner

from ..benchmark import POLICIES, capture_spine, configure, prepare_engine, spine_parser
from ..comparison.protocol import STOPS, sequence, validate
from ..runtime import shrink
from .footprint import mark
from .frontend import reconstruct


class Measured:
    """InferenceEngine holds its request lock while this borrowed runner is active."""

    eos_ids = STOPS

    def __init__(self, engine):
        self.engine = engine
        self.stream = torch.cuda.current_stream()
        self.last = None

    @torch.inference_mode()
    def generate(self, prompt, limit):
        # FastAPI may enter through a different worker thread on each call.
        start = time.perf_counter()
        with torch.cuda.stream(self.stream):
            ids, info = self.engine.generate(prompt, limit)
        self.last = (prompt, limit, ids, info, (time.perf_counter() - start) * 1000)
        return ids


class LocalConnection(HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=120)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


@contextmanager
def connection(app):
    # A private Unix socket avoids opening a TCP port. The calling process
    # is the only client. HTTP parsing and ASGI scheduling are still live.
    with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as sock:
        path = str(Path(directory) / "api.sock")
        sock.bind(path)
        cfg = uvicorn.Config(app, log_config=None, access_log=False, ws="none", loop="asyncio")
        server = uvicorn.Server(cfg)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        client = LocalConnection(path)
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Failed to start the private server")
                thread.join(0.01)
            yield client
        finally:
            client.close()
            server.should_exit = True
            thread.join(15)
            if thread.is_alive():
                raise RuntimeError("Failed to close the private server")


def call(client, model, text, limit):
    payload = {"input": text, "model": model, "max_output_tokens": limit, "store": False}
    start = time.perf_counter()
    client.request(
        "POST", "/v1/responses", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    response = client.getresponse()
    result = json.loads(response.read())
    elapsed = (time.perf_counter() - start) * 1000
    if response.status != 200:
        raise ValueError(f"Unexpected HTTP status {response.status}")
    return result, elapsed


def request(client, server, runner, text, limit):
    runner.last = None
    body, elapsed = call(client, server.MODEL_NAME, text, limit)
    prompt, budget, ids, info, inner = runner.last
    result = body["output"][0]["content"][0]["text"]
    expected = server.engine.tokenizer.decode(ids, skip_special_tokens=True)
    if (
        result != expected
        or budget != limit
        or body["usage"]["input_tokens"] != len(prompt)
        or body["usage"]["output_tokens"] != len(ids)
        or body["status"] != ("completed" if ids[-1] in STOPS else "incomplete")
        or inner > elapsed
    ):
        raise ValueError("Response text, status, usage or timing changed")
    return {
        "http_ms": elapsed,
        "generation_ms": inner,
        "visible_tokens": len(ids) - int(ids[-1] in STOPS),
        "passes": len(info["block_lengths"]),
        "first_token_ms": info["ttft_ms"],
        "text": result,
    }


def summary(rows):
    ms = sum(r["http_ms"] for r in rows)
    inner = sum(r["generation_ms"] for r in rows)
    n = sum(r["visible_tokens"] for r in rows)
    overhead = [r["http_ms"] - r["generation_ms"] for r in rows]
    return {
        "requests": len(rows),
        "visible_tokens": n,
        "http_tokens_s": 1000 * n / ms,
        "generation_tokens_s": 1000 * n / inner,
        "http_ms": ms,
        "generation_ms": inner,
        "median_overhead_ms": statistics.median(overhead),
        "mean_overhead_ms": statistics.mean(overhead),
        "p95_overhead_ms": statistics.quantiles(overhead, n=20)[18],
        "overhead_fraction": (ms - inner) / ms,
    }


def trial_policy(args, trial, server):
    if args.dual:
        from . import three

        meta = trial["environment"]
        if (
            meta.get("dual_tables") is not True
            or meta.get("three_fit_sha")
            != three.sha(args.work / "three-dual/manifest.json")
            or meta.get("three_sha") != three.sha(args.work / "three.so")
            or trial["policies"].get("all")
            != three.settings("all", server.engine.runner.engine)
        ):
            raise ValueError(
                "Expected the same dual-table trial and packed MLP weights"
            )
        return "all"
    if trial["policies"].get(args.policy) != POLICIES[args.policy]:
        raise ValueError("Expected the fitted DSpine benchmark")
    return args.policy


def replay(args, client, server, runner):
    raw = args.trial.read_bytes()
    trial = json.loads(raw)
    policy = trial_policy(args, trial, server)
    inputs = cases(args.fork, args.model)
    tok = server.engine.tokenizer
    # Prime the client, API thread, tokenizer and the first CUDA call on it.
    request(client, server, runner, "What is one plus one?", 8)
    rows = []
    groups = {}
    for g in ("instructions", "math"):
        group = trial["groups"][g]
        saved = group["rows"][policy]
        validate(group, g, inputs[g], saved)
        batch = []
        for case, row in zip(inputs[g], saved, strict=True):
            text = reconstruct(tok, case["prompt"])
            stats = request(client, server, runner, text, group["limit"])
            prompt, _, ids, info, _ = runner.last
            if (
                prompt != case["prompt"]
                or ids != sequence(row)
                or any(row[key] != info[key] for key in ("block_lengths", "lookup_rounds"))
            ):
                raise ValueError(f"Changed reply or acceptance path on {g} {case['index']}")
            batch.append(stats)
        groups[g] = summary(batch)
        rows.extend(batch)
    groups["all"] = summary(rows)
    print(groups)
    return {
        "trial_sha": hashlib.sha256(raw).hexdigest(),
        "scope": "Real HTTP over a private Unix socket, one keep-alive client. Time client JSON serialization through parsed reply including scheduling, chat template, tokenizer, generation and API response. Exclude process startup, model preparation, external networking and storage.",
        "groups": groups,
    }


@contextmanager
def prepared(args):
    """Borrow the benchmark model for ablations on previous policies."""
    base, weights = prepare_engine(args)
    p = base.depth
    del base, weights
    try:
        configure(p, args.policy)
        shrink(p)
        capture_spine(p, args.policy)
        runner = Measured(p)
        # Reuse the unmodified HTTP implementation. Only this experiment's
        # process uses an alternative runner when importing the server.
        with (
            patch.object(Runner, "from_pretrained", return_value=runner),
            patch.dict(
                os.environ,
                MINILLM_MODEL_PATH=str(args.model),
                MINILLM_BACKEND="minillm",
            ),
        ):
            from minillm import server
        yield server, runner, {}
    finally:
        p.close()


@contextmanager
def deployed(args, *, capacity=CONTEXT):
    """Use the actual server loader. Only wrap its timing boundary."""
    from ..runtime import POLICY, NVFP4Runner

    if args.policy != POLICY:
        raise ValueError(f"The NVFP4 server uses {POLICY}")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with patch.dict(
        os.environ,
        MINILLM_MODEL_PATH=str(args.model),
        MINILLM_BACKEND="nvfp4",
        MINILLM_NVFP4_MLP="dual3" if args.dual else "nvfp4",
        MINILLM_CONTEXT_LENGTH=str(capacity),
        MINILLM_FORK_WORK=str(args.fork),
        MINILLM_PCTREE_WORK=str(args.pctree),
        MINILLM_NVFP4_WORK=str(args.work),
    ):
        from minillm import server

    runner = server.engine.runner
    if not isinstance(runner, NVFP4Runner):
        raise TypeError("Expected the deployed NVFP4 backend")
    try:
        torch.cuda.synchronize()
        startup = time.perf_counter() - start
        memory = mark()
        generate = runner.generate_with_stats

        def timed(prompt, limit):
            start = time.perf_counter()
            ids, info = generate(prompt, limit)
            timed.last = (
                prompt,
                limit,
                ids,
                info,
                (time.perf_counter() - start) * 1000,
            )
            return ids, info

        with patch.object(runner, "generate_with_stats", timed):
            yield (
                server,
                timed,
                {
                    "backend": "nvfp4",
                    "server_load_seconds": startup,
                    "memory_after_load": memory,
                },
            )
    finally:
        runner.close()


@torch.inference_mode()
def run(args):
    if args.local or "minillm.server" in sys.modules or args.out.exists():
        raise ValueError(
            "Run separately with calibrated weights and a fresh output path"
        )
    if args.dual and not args.deployed:
        raise ValueError("Use --deployed to test the dual-table MLP")
    args.policies = [args.policy]
    loader = deployed if args.deployed else prepared
    with loader(args) as (server, runner, stats), connection(server.app) as client:
        if args.prompt is None:
            data = replay(args, client, server, runner)
        else:
            request(client, server, runner, "What is one plus one?", 8)
            data = request(client, server, runner, args.prompt, args.limit)
            print(data["text"])
    data.update(stats, policy="dual_all" if args.dual else args.policy)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", type=Path)
    mode.add_argument("--prompt")
    cli.add_argument("--limit", type=int, default=128)
    cli.add_argument(
        "--dual", action="store_true", help="Use the deployed three-bit MLP in all decoder layers"
    )
    cli.add_argument(
        "--deployed", action="store_true", help="Use MINILLM_BACKEND=nvfp4"
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

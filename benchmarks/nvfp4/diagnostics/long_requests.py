"""Compare long requests with ordinary and pipelined attention in the same server."""

import json
import sys

import torch

from benchmarks.forktree.data import digest
from benchmarks.forktree.engine import REQUEST
from benchmarks.forktree.native import CONTEXT
from minillm.runner import ContextLimitExceeded

from ..benchmark import parser
from ..comparison import span
from ..comparison.protocol import average, sequence, validate
from ..comparison.rival import measure
from ..runtime import MAX_CONTEXT, POLICY
from . import loopback
from .footprint import mark
from .frontend import reconstruct
from .scaling import wall_times

LIMIT = 128
BUDGETS = (1024, 1536, 2048, 4096, 6144, 8192)


def check_cache(p, prompt):
    """Poison all entries differently to catch reads outside the valid prefix."""
    p.cache.zero_()
    token = p.prefill(prompt)
    n = len(prompt)
    expected = p.cache[:, :n].clone()
    p.cache.fill_(0x7FFF)
    if token != p.long.prefill(prompt) or not torch.equal(expected, p.cache[:, :n]):
        raise ValueError("The first token or a prompt KV plane changed")


def compare(runner, rows, budget):
    # Same weights and cache allocation. The control can use the same long
    # context, but bypasses both of the long-prompt optimizations.
    engine = runner.engine
    jobs = {"normal": engine.generate, "service": runner.generate_with_stats}
    batches = {k: [] for k in jobs}
    for generate in jobs.values():
        generate(rows[0]["prompt"], LIMIT)
    for i, row in enumerate(rows):
        for name in list(jobs)[:: (-1) ** i]:
            batches[name].extend(measure([row], LIMIT, jobs[name]))
    proof = {"input_sha": digest(rows), "limit": LIMIT}
    for batch in batches.values():
        validate(proof, f"{budget}-12", rows, batch, limit=LIMIT, capacity=runner.capacity)
    # Reject any difference in IDs, stops, accepted block lengths or lookup flags.
    average(list(batches.values()))
    return {
        **proof,
        "requests": len(rows),
        "prompt_tokens": len(rows[0]["prompt"]),
        "visible_tokens": sum(len(r["output_ids"]) for r in batches["normal"]),
        **wall_times(batches),
    }, batches["normal"][0]


def edges(runner, row):
    """Exercise both sides of the dispatch boundary and exactly full requests."""
    p = runner.engine
    source = row["prompt"] + REQUEST["ids"] * 16
    probes = [(CONTEXT - 1, LIMIT), (CONTEXT, LIMIT), (CONTEXT + 1, LIMIT)]
    probes.extend((runner.capacity - n, n) for n in (1, 63, 127, LIMIT))
    for size, limit in probes:
        prompt = source[:size]
        if len(prompt) != size:
            raise ValueError("Not enough input tokens for the boundary check")
        p.cache.zero_()
        ref, path = p.generate(prompt, limit)
        p.cache.fill_(0x7FFF)
        ids, info = runner.generate_with_stats(prompt, limit)
        if ids != ref or any(path[k] != info[k] for k in ("block_lengths", "lookup_rounds")):
            raise ValueError("A capacity boundary changed the response or path")
    try:
        runner.generate(source[: runner.capacity], 1)
    except ContextLimitExceeded:
        return probes
    raise ValueError("The runner accepted an oversized request")


def run(args):
    if args.local or args.out.exists() or "minillm.server" in sys.modules:
        raise ValueError("Use prepared weights, a fresh process and a new results path")
    if args.requests < 2 or args.requests % 2:
        raise ValueError("Use a positive even number of requests for paired timing")
    args.policy = POLICY
    result = {
        "policy": POLICY,
        "mlp": "dual3" if args.dual else "nvfp4",
        "capacity": MAX_CONTEXT,
        "groups": {},
    }
    with loopback.deployed(args, capacity=MAX_CONTEXT) as (server, timed, stats):
        result.update(stats)
        runner = server.engine.runner
        tok = server.engine.tokenizer
        checks = []
        with torch.cuda.stream(runner.stream), torch.inference_mode():
            for budget in BUDGETS:
                rows = span.questions(tok, budget, 12, args.requests, start=320)
                if budget > CONTEXT:
                    check_cache(runner.engine, rows[0]["prompt"])
                record, ref = compare(runner, rows, budget)
                result["groups"][budget] = record
                checks.append((rows[0]["prompt"], ref))
                print(
                    budget,
                    *(record[k]["wall_ms_per_request"] for k in ("normal", "service")),
                )
            result["boundaries"] = edges(runner, rows[0])
            result["memory_after_generation"] = mark()
        with loopback.connection(server.app) as client:
            for prompt, ref in reversed(checks):
                loopback.request(client, server, timed, reconstruct(tok, prompt), LIMIT)
                ids, _, reply, info, _ = timed.last
                if (
                    ids != prompt
                    or reply != sequence(ref)
                    or any(info[k] != ref[k] for k in ("block_lengths", "lookup_rounds"))
                ):
                    raise ValueError("HTTP changed the prompt, reply, stop or accepted path")
            result["http_matches"] = len(checks)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--requests", type=int, default=24)
    cli.add_argument("--dual", action="store_true")
    run(cli.parse_args())

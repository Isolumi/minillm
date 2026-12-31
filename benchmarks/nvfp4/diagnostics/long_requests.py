"""Compare long requests with ordinary and pipelined attention in the same server."""

import copy
import json
import sys

import torch

from benchmarks.forktree.data import digest
from benchmarks.forktree.engine import REQUEST
from benchmarks.forktree.native import CONTEXT
from minillm.runner import ContextLimitExceeded
from minillm.tokenizer import encode

from ..benchmark import parser
from ..comparison import span
from ..comparison.protocol import average, sequence, validate
from ..comparison.rival import measure
from ..runtime import MAX_CONTEXT, POLICY
from . import loopback, three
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


def control(runner):
    """Use one graph for the whole request with the same weights and KV buffers."""
    engine = copy.copy(runner.engine)
    engine.target_transition = None
    return engine


def compare(runner, rows, budget):
    engine = control(runner)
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
    p = control(runner)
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


def growing(runner, tok, *, three_bit):
    """Check the switch inside a single reply. Only the target graph should change."""
    prompts = [
        (
            "Return a JSON array of the positive integers from 1 to 10000 in ascending order. "
            "Write out every integer in full. Do not use ellipses or any other text."
        ),
        (
            'Generate 3000 short log records for a test in lines of the form "001. ready" then '
            '"002. ready" and so on, with the numbers increasing by one each line. Start immediately '
            "and continue to record 3000."
        ),
        (
            "Create a line-by-line list of the first 3500 even numbers and their squares in the "
            'form "2 squared is 4". Start now. Include every row individually.'
        ),
        (
            "I need a CSV with a header row and 2000 numbered rows of synthetic transactions. "
            "The columns are id, date, amount, status. Fill in the entire file as CSV with no surrounding text."
        ),
    ]
    jobs = {"normal": control(runner).generate, "service": runner.generate_with_stats}
    cache = runner.engine.cache
    result = []
    for i, text in enumerate(prompts):
        ids = encode(tok, text)
        row = {"index": i, "prompt": ids}
        limit = 4096 if three_bit or i in (1, 2) else 8192
        batches = {}
        for j, name in enumerate(list(jobs)[:: (-1) ** i]):
            cache.fill_(0x7FFF if j else 0)
            batches[name] = measure([row], limit, jobs[name])
            end = len(ids) + len(sequence(batches[name][0])) - 1
            if not j:
                expected = cache[:, :end].clone()
            elif not torch.equal(expected, cache[:, :end]):
                raise ValueError("The graph transition changed the committed KV cache")
        del expected
        mean = average(list(batches.values()))[0]
        prefix = len(ids)
        changed = 0
        for count in mean["block_lengths"]:
            changed += prefix >= CONTEXT
            prefix += count
        if prefix != end:
            raise ValueError("Cache and committed pass lengths disagree")
        result.append(
            {
                "prompt_tokens": len(ids),
                "limit": limit,
                "visible_tokens": len(mean["output_ids"]),
                "passes": len(mean["block_lengths"]),
                "long_passes": changed,
                "total_ms": {k: v[0]["total_ms"] for k, v in batches.items()},
            }
        )
    if not any(row["long_passes"] for row in result):
        raise ValueError("No request reached the second verifier")
    return result


def run(args):
    if args.local or args.out.exists() or "minillm.server" in sys.modules:
        raise ValueError("Use prepared weights, a fresh process and a new results path")
    if args.requests < 2 or args.requests % 2:
        raise ValueError("Use a positive even number of requests for paired timing")
    args.policy = POLICY
    result = {
        "policy": POLICY,
        "mlp": three.server_name(args.table),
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
            if args.growing:
                result["growing"] = growing(runner, tok, three_bit=args.table is not None)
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
    three.add_table_options(cli)
    cli.add_argument(
        "--growing", action="store_true", help="Also check long replies to short prompts"
    )
    run(cli.parse_args())

"""Check every longer prefill length, then time paired prompts at selected lengths."""

import copy
import json
import statistics
import time

import torch

from benchmarks.forktree.engine import REQUEST

from ..benchmark import configure, parser, prepare_engine, source_sha
from ..prompt_plans import LAST, LONGEST

# Include both sides of tile boundaries and the untuned 225–256 interval.
LENGTHS = (
    200,
    214,
    220,
    242,
    257,
    280,
    300,
    320,
    337,
    372,
    384,
    398,
    410,
    435,
    459,
    489,
    501,
    512,
    521,
    574,
    602,
    635,
    640,
    672,
    704,
    735,
    784,
    810,
    877,
    916,
    957,
    976,
    1024,
    1064,
    1120,
    1151,
)


def compare(control, candidate, ids):
    n = len(ids)
    first = control.prefill(ids)
    cache = control.cache[:, :n].clone()
    candidate.cache[:, :n].fill_(0x7FFF)
    other = candidate.prefill(ids)
    if first != other or not torch.equal(cache, candidate.cache[:, :n]):
        raise ValueError(f"Prefill changed first token or cache at length {n}")


def paired(runners, ids, repeats):
    timings = {k: [] for k in runners}
    for i in range(repeats + 2):
        for name in reversed(runners) if i % 2 else runners:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            runners[name].prefill(ids)
            torch.cuda.synchronize()
            if i >= 2:
                timings[name].append(1e3 * (time.perf_counter() - begin))
    return timings


@torch.inference_mode()
def run(args):
    if args.repeats < 2 or args.repeats % 2:
        raise ValueError("Use an even number of repeats of at least two")
    args.policies = ["qkv4", "extended4"]
    base, _ = prepare_engine(args, draft=False)
    try:
        runners = {name: copy.copy(base) for name in args.policies}
        for name, p in runners.items():
            configure(p, name, draft=False)
        extended = sum(rows > LAST for rows, _, _ in base.plans.handles)
        if not extended:
            raise ValueError("No extended plans passed the device checks")
        print("Longer plans", extended, flush=True)
        prompt = REQUEST["ids"]
        ids = prompt * (1 + LONGEST // len(prompt))
        for n in range(LAST + 1, LONGEST + 1):
            compare(*runners.values(), ids[:n])
        print("Lengths checked", LONGEST - LAST, flush=True)
        times = {}
        for n in LENGTHS:
            times[n] = paired(runners, ids[:n], args.repeats)
            print(
                n,
                *(round(statistics.median(t), 4) for t in times[n].values()),
                flush=True,
            )
        result = {
            "nvfp4_sha": source_sha(),
            "plans": extended,
            "verified_lengths": [LAST + 1, LONGEST],
            "timings_ms": times,
        }
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        base.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--repeats", type=int, default=10)
    run(cli.parse_args())

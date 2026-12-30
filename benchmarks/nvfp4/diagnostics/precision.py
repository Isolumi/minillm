"""Cross prompt KV and decode precision on exactly the same FP16 reference prefixes."""

import copy
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.forktree.data import cases
from benchmarks.forktree.engine import REQUEST
from benchmarks.forktree.native import WIDTH

from ..benchmark import (
    POLICIES,
    Engine,
    configure,
    prepare_engine,
    spine_parser,
)
from ..comparison.paired import interval, resample
from ..comparison.protocol import sequence, validate
from .fp16 import Half

# Each key names the prompt route first, the decode route second. The
# counterfactual paths are teacher-forced replays, never timed generators.
LINKS = {
    "change_prompt_on_fp16": ("fp16_fp16", "fp8_fp16"),
    "change_prompt_on_fp8": ("fp16_fp8", "fp8_fp8"),
    "change_prompt_on_nvfp4": ("fp16_nvfp4", "fp8_nvfp4"),
    "change_decode_only": ("fp16_fp16", "fp16_nvfp4"),
    "change_decode_after_fp8": ("fp8_fp16", "fp8_nvfp4"),
    "change_fp8_to_nvfp4": ("fp8_fp8", "fp8_nvfp4"),
    "use_shortlist_on_fp16_prompt": ("fp16_dense", "fp16_nvfp4"),
    "use_shortlist_on_fp8_prompt": ("fp8_dense", "fp8_nvfp4"),
}


class Heads(Engine):
    """Keep both decisions for a fixed final hidden state."""

    def _score(self, last):
        selected = super()._score(last)
        if torch.cuda.is_current_stream_capturing():
            self.dense = torch.mm(last, self.head.T, out_dtype=torch.float32).half().argmax(-1)
        return selected


def statistics(traces):
    """One summary per method and paired change, keeping request boundaries."""
    if not traces or not any(len(gold) > 1 for gold, _ in traces):
        raise ValueError("Need at least one decode decision")
    names = {k for left, right in LINKS.values() for k in (left, right)}
    sections = {k: [] for k in sorted(names)}
    changes = {k: [] for k in LINKS}
    for gold, pred in traces:
        if not gold or set(pred) != names or any(len(s) != len(gold) for s in pred.values()):
            raise ValueError("Incomplete precision replay")
        for name, ids in pred.items():
            n = sum(i != j for i, j in zip(ids[1:], gold[1:], strict=True))
            sections[name].append([ids[0] != gold[0], n, int(ids == gold)])
        for label, (a, b) in LINKS.items():
            x, y = pred[a], pred[b]
            row = [len(gold) - 1, int(x[0] != y[0]), 0, 0, 0]
            for i, j, t in zip(x[1:], y[1:], gold[1:], strict=True):
                if i != j:
                    row[2] += 1
                    row[3] += int(i == t)
                    row[4] += int(j == t)
            changes[label].append(row)
    queries = len(traces)
    dec = sum(len(gold) - 1 for gold, _ in traces)
    methods = {}
    for name, rows in sections.items():
        first, later, same = map(int, np.sum(rows, axis=0))
        methods[name] = {
            "first_mismatches": first,
            "decode_mismatches": later,
            "decode_agreement": 1 - later / dec,
            "all_decisions_match": same,
        }
    switches = {}
    for key, rows in changes.items():
        n, first, changed, lost, gained = map(int, np.sum(rows, axis=0))
        a, b = LINKS[key]
        if (
            n != dec
            or methods[a]["decode_mismatches"] + lost - gained != methods[b]["decode_mismatches"]
        ):
            raise ValueError("Inconsistent disagreement counts")
        samples = resample([rows])
        net = samples[:, 4] - samples[:, 3]
        valid = samples[:, 0] > 0
        switches[key] = {
            "before": a,
            "after": b,
            "first_changed": first,
            "decode_changed": changed,
            "fell_out_of_agreement": lost,
            "recovered_agreement": gained,
            "net_agreement_pp": 100 * (gained - lost) / n,
            "net_agreement_pp_95": interval(100 * net[valid] / samples[valid, 0]),
        }
    return {
        "requests": queries,
        "decisions_after_prefill": dec,
        "methods": methods,
        "switches": switches,
    }


def continuation(p, ids, first, *, second=None, margins=None):
    # Before writing a block, the cache contains the full prompt followed by
    # real reference tokens only. Every block has its own lower-triangular mask.
    result = [first]
    dense = [second]
    for i in range(0, len(ids) - 1, WIDTH):
        n = min(len(ids) - i - 1, WIDTH)
        p._copy_plan(ids[i], ids[i + 1 : i + n])
        p.target_graph.replay()
        result.extend(p.choices[:n].tolist())
        if margins is not None:
            margins.extend(p.confidence[:n, 1].tolist())
        if second is not None:
            dense.extend(p.dense[:n].tolist())
        p.pos.add_(n)
        p.lengths[1:].add_(n)
    return result if second is None else (result, dense)


def restore(p, kv):
    # The first 72 planes are K and V for each of 36 target layers. No
    # draft computation, acceptance decision or draft state affects a row.
    n = kv.size(1)
    p.cache[:72, :n].copy_(kv)
    p.pos.copy_(torch.arange(n, n + WIDTH, device="cuda"))
    p.lengths[1:].fill_(n + WIDTH)


def half(args, data, cache):
    args.policies = ["draft4"]  # No NVFP4 target allocation on this route.
    p, _ = prepare_engine(args, engine=Half, draft=False)
    build = not cache
    try:
        p.capture(ordered=True, fast_context=True)
        for i, (prompt, ids, pred) in enumerate(data):
            if build:
                first = p.prefill(prompt)
                cache.append(p.cache[:72, : len(prompt)].cpu())
                pred["fp16_fp16"] = continuation(p, ids, first)
            else:
                restore(p, cache[i])
                cache[i] = None
                pred["fp8_fp16"] = continuation(p, ids, pred["fp8_fp8"][0])
    finally:
        p.close()


def changed(args, data, cache):
    args.policies = ["compact", args.policy]
    base, _ = prepare_engine(args, engine=Heads, draft=False)
    try:
        ordinary, p = copy.copy(base), copy.copy(base)
        for q, name in ((ordinary, "compact"), (p, args.policy)):
            configure(q, name, draft=False)
            q.capture(ordered=False, fast_context=True)
        for i, (prompt, ids, pred) in enumerate(data):
            # Reuse the same FP16 KV bytes for both lower precision decoders.
            first = pred["fp16_fp16"][0]
            restore(ordinary, cache[i])
            pred["fp16_fp8"] = continuation(ordinary, ids, first)
            restore(p, cache[i])
            pred["fp16_nvfp4"], pred["fp16_dense"] = continuation(p, ids, first, second=first)
            dense = ordinary.prefill(prompt)
            cache[i] = ordinary.cache[:72, : len(prompt)].cpu()
            pred["fp8_fp8"] = continuation(ordinary, ids, dense)
            selected = p.prefill(prompt)
            if not torch.equal(cache[i], p.cache[:72, : len(prompt)].cpu()):
                raise ValueError("The two FP8 prompt KV tensors must be identical")
            pred["fp8_nvfp4"], pred["fp8_dense"] = continuation(p, ids, selected, second=dense)
    finally:
        base.close()


def inputs(args):
    db = cases(args.fork, args.model, remaining=args.fresh)
    labels = ("fresh_instructions", "fresh_math") if args.fresh else ("instructions", "math")
    raw = args.reference.read_bytes()
    trial = json.loads(raw)
    if (
        trial["policies"].get("reference", False) is not None
        or trial["environment"]["model_revision"] != REQUEST["revision"]
    ):
        raise ValueError("Unexpected Qwen revision")
    groups = {}
    for name in labels:
        batch = trial["groups"][name]
        outputs = batch["rows"]["reference"]
        validate(batch, name, db[name], outputs)
        groups[name] = [
            (case["prompt"], sequence(row), {}) for case, row in zip(db[name], outputs, strict=True)
        ]
    return hashlib.sha256(raw).hexdigest(), groups


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local or not POLICIES[args.policy].get("output_rank"):
        raise ValueError("Use a calibrated shortlist policy and a new path")
    sha, groups = inputs(args)
    rows = [row for group in groups.values() for row in group]
    cache = []
    print(
        "prompts",
        len(rows),
        "KV host GB",
        sum(len(x[0]) for x in rows) * 72 * 1024 * 2 / 1e9,
        flush=True,
    )
    for step in (half, changed, half):
        step(args, rows, cache)
        gc.collect()
        torch.cuda.empty_cache()
        print(
            step.__name__,
            list(rows[0][2]),
            round(torch.cuda.memory_allocated() / 2**30, 2),
            flush=True,
        )
    result = {
        "policy": args.policy,
        "configuration": POLICIES[args.policy],
        "reference_sha": sha,
        "scope": (
            "Fixed FP16 reference prefixes. The first label names the prefill and the second "
            "names the decoder. Dense uses the same NVFP4 hidden states and a full FP16 "
            "output matrix. FP16 uses a 32-slot replay of the original one-row reference. "
            "Resample entire prompts 10,000 times within each group. A match counts every "
            "decision on a reference path, including the stop token."
        ),
        "groups": {
            k: statistics([(ids, pred) for _, ids, pred in batch]) for k, batch in groups.items()
        },
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)

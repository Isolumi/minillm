"""Estimate how often a single early draft could start on the right branch.

Apply the final normalization and the normal target output head directly to
intermediate verifier states. No predictor training or changes to token choices.
"""

import copy
import json
from collections import Counter

import torch

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import lookup, prompt_index
from benchmarks.forktree.native import WIDTH

from ..benchmark import Engine, capture_spine, configure, prepare_engine, spine_parser

LAYERS = (9, 18, 26, 30, 33, 34, 35)


class Tap:
    def __init__(self, matrix):
        self.matrix = matrix

    def norm(self, *args):
        z, self.state = self.matrix.norm(*args)
        return z, self.state

    def rotate(self, *args):
        return self.matrix.rotate(*args)


class Probe(Engine):
    def _verify(self):
        super()._verify()
        # Commit is already complete. The input residual for block i (zero based)
        # includes the output of the first i transformer layers.
        predictions = [
            self._score(self.normalize(self.target_blocks[i].qkv.state, self.norm)[0])
            for i in LAYERS
        ]
        self.guesses = torch.stack(
            [self.tree[0], self.search.parents.long(), self.choices, *predictions]
        )


def endpoint(children, choices, eos):
    """The matching path ends at the parent of the first prediction outside the tree."""
    slot = 0
    for _ in range(len(choices)):
        token = choices[slot]
        child = children.get((slot, token))
        if child is None or token in eos:
            return slot, token
        slot = child
    raise ValueError("Cyclic tree")


def observe(counts, rows, result, eos):
    tokens, parents, final, *early = rows
    children = {(parent, tokens[i]): i for i, parent in enumerate(parents) if parent >= 0}
    actual = endpoint(children, final, eos)
    mask = result[WIDTH + 2] & ((1 << WIDTH) - 1)
    if actual != (mask.bit_length() - 1, result[result[0]]):
        raise ValueError("Failed to reproduce the actual draft endpoint")
    for index, guesses in zip(LAYERS, early, strict=True):
        guess = endpoint(children, guesses, eos)
        item = counts[index]
        item["pairs"] += 1
        item["same_slot"] += int(guess[0] == actual[0])
        item["correction_if_slot_known"] += int(guesses[actual[0]] == actual[1])
        item["joint"] += int(guess == actual)


def evaluate(p, rows):
    counts = {layer: Counter() for layer in LAYERS}
    steps = 0
    for case in rows:
        prompt = case["prompt"]
        source = prompt_index(prompt)
        ids = [p.prefill(prompt)]
        p.search.reset(prompt, ids[0], 512)
        while len(ids) < 512 and ids[-1] not in p.eos:
            copy_tokens = lookup(source, prompt, ids)
            if copy_tokens:
                p._copy_plan(ids[-1], copy_tokens)
            else:
                p.draft_graph.replay()
            p.target_graph.replay()
            result = p.search.result.tolist()
            ids.extend(result[1 : result[0] + 1])
            steps += 1
            if copy_tokens or len(ids) >= 512 or ids[-1] in p.eos or lookup(source, prompt, ids):
                continue
            observe(counts, p.guesses.tolist(), result, p.eos)
    return {"input_sha": digest(rows), "requests": len(rows), "passes": steps, "taps": counts}


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local:
        raise ValueError("Use a fresh path and calibrated weights")
    args.policies = [args.policy]
    data = cases(args.fork, args.model)
    base, _ = prepare_engine(args, engine=Probe)
    try:
        p = copy.copy(base.depth)
        configure(p, args.policy)
        for index in LAYERS:
            block = p.target_blocks[index]
            block.qkv = Tap(block.qkv)
        capture_spine(p, args.policy)
        groups = {}
        for key in ("dev_instructions", "dev_math"):
            group = groups[key] = evaluate(p, data[key])
            print(
                key,
                {i: round(v["joint"] / v["pairs"], 3) for i, v in group["taps"].items()},
                flush=True,
            )
        result = {
            "policy": args.policy,
            "groups": groups,
            "layers_required_by_draft": list(p.features),
            "scope": (
                "Untimed development diagnostic. Only consecutive model-drafted passes count. "
                "Joint prediction needs the exact ending slot and its correction or bonus token. "
                "The untrained intermediate head predicts only one outcome. Earlier layers would "
                "also require predicting missing KV features. No such adapter is used here."
            ),
        }
        with args.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    finally:
        base.close()


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

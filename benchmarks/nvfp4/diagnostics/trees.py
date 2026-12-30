"""Measure complete requests with the same drafter and 16, 32, 48 or 64 target rows."""

import ctypes as C
import json

import torch

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.native import check, pointers

from ..benchmark import POLICIES, parser, prepare_engine, variant
from ..comparison.protocol import sequence
from ..engine import Engine
from ..search import SHORTLIST, BucketSearch
from .widths import WIDTHS, resize


class Tree(BucketSearch):
    def __init__(self, p, weights, work, width):
        if width not in WIDTHS or SHORTLIST != 512:
            raise ValueError("Unexpected tree shape")
        self.width = width
        lib = C.CDLL(str((work / "tree.so").resolve()))
        lib.propose.argtypes = [C.c_void_p] * 9 + [C.c_int]
        lib.index_paths.argtypes = [C.c_void_p] * 4 + [C.c_int]
        lib.complete.argtypes = [C.c_void_p] * 11 + [C.c_int] * 4
        super().__init__(
            p.products.lib, lib, weights, p.mapping, branches=width - 1, temperature=1.4
        )
        self.parents = torch.empty(width, dtype=torch.int32, device="cuda")
        self.nodes = torch.empty((width, 4), dtype=torch.int32, device="cuda")
        self.edges = torch.empty((width, SHORTLIST), device="cuda", dtype=torch.float32)
        self.selected = torch.empty(32, dtype=torch.int32, device="cuda")
        self.chain = torch.arange(-1, width - 1, device="cuda", dtype=torch.int32)
        self.paths = torch.zeros((width, 32), device="cuda", dtype=torch.int32)

    def path(self, tree):
        check(self.planner.index_paths(*pointers(tree, self.parents, self.paths), self.width))
        return self.paths

    def plan(self, root, logits, tree):
        root, ids, values, bias = self.candidates(root, logits)
        if tree.shape != (3, self.width) or ids.shape != (15, SHORTLIST):
            raise ValueError("Mismatched tree buffers")
        check(
            self.planner.propose(
                *pointers(root, ids, values, bias, tree, self.parents, self.nodes, self.edges),
                self.width,
            )
        )

    def commit(self, tree, choices, pos, lengths, buf, cache, eos):
        if (
            tree.shape != (3, self.width)
            or choices.shape != pos.shape
            or pos.shape != (self.width,)
            or any(t.dtype != torch.int64 for t in (choices, pos, buf, tree))
            or not buf.numel()
            or lengths.shape != (2,)
            or lengths.dtype != torch.int32
            or cache.ndim != 3
            or cache.shape[0] != 82
            or cache.shape[1] < self.width
            or cache.shape[2] != 1024
            or cache.dtype != torch.int16
            or len(eos) != 2
        ):
            raise ValueError("Unexpected tree or cache layout")
        check(
            self.planner.complete(
                *pointers(
                    tree,
                    self.parents,
                    choices,
                    pos,
                    lengths,
                    buf,
                    self.limit,
                    self.result,
                    cache,
                    self.selected,
                ),
                cache.shape[1],
                *eos,
                self.width,
            )
        )


class Variable(Engine):
    def prefill(self, prompt):
        # Share the normal graph's 32-row first-token operation and KV writes.
        first = self.original.prefill(prompt)
        self.pos.copy_(torch.arange(len(prompt), len(prompt) + len(self.pos), device="cuda"))
        return first

    def generate(self, prompt, limit):
        if len(prompt) + limit + len(self.pos) > self.cache.shape[1]:
            raise ValueError("Insufficient verifier scratch")
        return super().generate(prompt, limit)

    def _paths(self):
        return self.search.path(self.tree)

    def _copy_plan(self, root, guesses):
        width = len(self.pos)
        n = min(len(guesses), width - 1)
        ids = [root, *guesses[:n]] + [self.mask] * (width - n - 1)
        depths = list(range(n + 1)) + [0] * (width - n - 1)
        self.tree[:2].copy_(torch.tensor([ids, depths], device="cuda", dtype=torch.long))
        self.search.linear(n)


def check_results(trial):
    for group in trial["groups"].values():
        original = group["rows"]["quick4"]
        for name, rows in group["rows"].items():
            for x, y in zip(rows, original, strict=True):
                if x["index"] != y["index"] or sequence(x) != sequence(y):
                    raise ValueError(f"Changed output for {name} at request {x['index']}")
                if name == "slots32" and x["block_lengths"] != y["block_lengths"]:
                    raise ValueError("The 32-row search changed the accepted path")


@torch.inference_mode()
def run(args):
    args.policies = ["quick4"]
    p, weights = prepare_engine(args)
    try:
        base = variant(p, weights, "quick4", args.pctree)
        generators = {"quick4": base.generate}
        settings = {"quick4": POLICIES["quick4"]}
        for width in WIDTHS:
            q = resize(base, args.work, width, cls=Variable)
            q.original = base
            search = Tree(q, weights, args.work, width)
            q.capture(search=search, ordered=True, fast_context=True)
            name = f"slots{width}"
            generators[name] = q.generate
            settings[name] = {**POLICIES["quick4"], "slots": width, "planner": "extended"}
        evaluate(
            generators,
            args.suite,
            cases(args.fork, args.model),
            args.offset,
            args.out,
            policies=settings,
            # Keep 64 scratch positions after the 1,024-token warmup.
            warmup_limit=96,
        )
        check_results(json.loads(args.out.read_bytes()))
    finally:
        p.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--suite", choices=("dev", "mix"), default="mix")
    cli.add_argument("--offset", type=int, default=0)
    opts = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(opts)

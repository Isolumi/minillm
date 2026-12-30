"""Measure complete requests with the same drafter and 16, 32, 48 or 64 target rows."""

import ctypes as C
import hashlib
import json

import torch

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.native import Search, check, pointers

from .. import spine
from ..benchmark import POLICIES, parser, prepare_engine, uses_spine, variant
from ..comparison.protocol import sequence
from ..engine import Engine
from ..search import SHORTLIST, BucketSearch
from .widths import WIDTHS, resize


class Slots:
    """Common variable-width buffers, path indexing and commit for either proposal model."""

    def setup(self, work, width, filename, depth, shortlist, costs=None):
        if width not in WIDTHS:
            raise ValueError("Unexpected tree shape")
        self.width, self.depth, self.shortlist = width, depth, shortlist
        self.planner = lib = C.CDLL(str((work / filename).resolve()))
        lib.setup.argtypes = [C.c_int] * 3
        check(lib.setup(32, depth, shortlist))
        self.costs = costs
        self.propose = lib.propose if costs is None else lib.propose_priced
        types = [C.c_void_p] * 9 + [C.c_int]
        if costs is not None:
            if (
                costs.shape != (3, 3, 5)
                or costs.dtype != torch.float32
                or not costs.is_cuda
                or not costs.is_contiguous()
            ):
                raise ValueError("Invalid tree prices")
            types = [C.c_void_p] * 11 + [C.c_int]
        self.propose.argtypes = types
        lib.index_paths.argtypes = [C.c_void_p] * 4 + [C.c_int]
        lib.complete.argtypes = [C.c_void_p] * 11 + [C.c_int] * 4
        self.parents = torch.empty(width, dtype=torch.int32, device="cuda")
        self.nodes = torch.empty((width, 4), dtype=torch.int32, device="cuda")
        self.edges = torch.empty((width, shortlist), device="cuda", dtype=torch.float32)
        self.selected = torch.empty(32, dtype=torch.int32, device="cuda")
        self.chain = torch.arange(-1, width - 1, device="cuda", dtype=torch.int32)
        self.paths = torch.zeros((width, 32), device="cuda", dtype=torch.int32)

    def reset(self, prompt, first, limit):
        super().reset(prompt, first, limit)
        if self.costs is not None:
            self.result[:1].zero_()

    def path(self, tree):
        check(self.planner.index_paths(*pointers(tree, self.parents, self.paths), self.width))
        return self.paths

    def build(self, root, ids, values, bias, tree):
        if (
            tree.shape != (3, self.width)
            or root.numel() < 1
            or root.dtype != torch.long
            or tree.dtype != torch.long
            or ids.shape != (self.depth, self.shortlist)
            or ids.dtype != torch.long
            or values.shape != ids.shape
            or values.dtype != torch.bfloat16
            or bias.shape != (*ids.shape, self.shortlist)
            or bias.dtype != torch.bfloat16
        ):
            raise ValueError("Mismatched tree buffers")
        args = (root, ids, values, bias, tree, self.parents, self.nodes, self.edges)
        if self.costs is not None:
            args += (self.result, self.costs)
        check(self.propose(*pointers(*args), self.width))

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


class Tree(Slots, BucketSearch):
    def __init__(self, p, weights, work, width):
        super().__init__(
            p.products.lib, None, weights, p.mapping, branches=width - 1, temperature=1.4
        )
        self.setup(work, width, "tree.so", 15, SHORTLIST)

    def plan(self, root, logits, tree):
        self.build(*self.candidates(root, logits), tree)


class SpineTree(Slots, Search):
    def __init__(self, p, work, width, *, costs=None):
        super().__init__(p.products.lib, None)
        self.setup(work, width, "tree_spine.so", spine.DEPTH, spine.SHORTLIST, costs)

    def plan(self, root, ids, values, bias, tree, *, query):
        self.build(root, ids, values, bias, tree)


class Variable(Engine):
    def _draft(self):
        if self.spine is None:
            return super()._draft()
        # DSpine still proposes 31 positions even if the verifier has room for fewer.
        self.spine.propose(self, positions=self.pos[:1] + self.draft_offsets)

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


def check_results(trial, policy="quick4"):
    for group in trial["groups"].values():
        original = group["rows"][policy]
        for name, rows in group["rows"].items():
            for x, y in zip(rows, original, strict=True):
                if x["index"] != y["index"] or sequence(x) != sequence(y):
                    raise ValueError(f"Changed output for {name} at request {x['index']}")
                if name == "slots32" and x["block_lengths"] != y["block_lengths"]:
                    raise ValueError("The 32-row search changed the accepted path")


@torch.inference_mode()
def run(args):
    policy = args.policy
    args.policies = [policy]
    p, weights = prepare_engine(args)
    try:
        base = variant(p, weights, policy, args.pctree)
        generators = {policy: base.generate}
        settings = {policy: POLICIES[policy]}
        for width in WIDTHS:
            q = resize(base, args.work, width, cls=Variable)
            q.original = base
            if uses_spine(policy):
                search = SpineTree(q, args.work, width, costs=base.search.costs)
                q.draft_offsets = torch.arange(32, device="cuda")
            else:
                search = Tree(q, weights, args.work, width)
            q.capture(search=search, ordered=True, fast_context=True)
            name = f"slots{width}"
            generators[name] = q.generate
            settings[name] = {**POLICIES[policy], "slots": width, "planner": "extended"}
        planner = "tree_spine" if uses_spine(policy) else "tree"
        evaluate(
            generators,
            args.suite,
            cases(args.fork, args.model),
            args.offset,
            args.out,
            policies=settings,
            extra_metadata={
                f"{k}_binary_sha": hashlib.sha256((args.work / f"{k}.so").read_bytes()).hexdigest()
                for k in ("rows", planner, "nvfp4")
            },
            # Keep 64 scratch positions after the 1,024-token warmup.
            warmup_limit=96,
        )
        check_results(json.loads(args.out.read_bytes()), policy)
    finally:
        p.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    supported = [
        "quick4",
        *(k for k in POLICIES if uses_spine(k) and not POLICIES[k].get("compact_scales")),
    ]
    cli.add_argument("--policy", choices=supported, default="quick4")
    cli.add_argument("--suite", choices=("dev", "mix"), default="mix")
    cli.add_argument("--offset", type=int, default=0)
    opts = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(opts)

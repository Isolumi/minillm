"""Compare tree search with chain proposals using the same DSpark scores.

Keep proposal projection, shortlist, and the pairwise bias computation even
for the zero-bias control. Compare row counts separately from tree topology.
"""

import json

import torch
import triton
import triton.language as tl

from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.native import check, pointers

from ..benchmark import POLICIES, parser, prepare_engine, variant
from ..search import SHORTLIST
from .trees import Tree, Variable, check_results, resize


@triton.jit
def _chain(Root, Ids, Scores, Bias, TreeIds, Parents, M: tl.constexpr, WIDTH: tl.constexpr):
    lane = tl.arange(0, WIDTH)
    i = tl.arange(0, M)
    last = 0
    # Each step sees one predecessor. Other candidates are never verified.
    token = tl.full((WIDTH,), 0, tl.int64) + tl.load(Root)
    for d in tl.static_range(15):
        values = tl.load(Scores + d * M + i).to(tl.float32)
        bonus = tl.load(Bias + (d * M + last) * M + i).to(tl.float32)
        last = tl.argmax(values + bonus, 0)
        item = tl.load(Ids + d * M + last)
        token = tl.where(lane == d + 1, item, token)
    tl.store(TreeIds + lane, token)
    tl.store(TreeIds + WIDTH + lane, tl.where(lane < 16, lane, 0))
    tl.store(Parents + lane, tl.where(lane < 16, lane - 1, -1))


class Proposal(Tree):
    def __init__(self, p, weights, work, width, topology):
        super().__init__(p, weights, work, width)
        self.topology = topology
        if topology == "independent":
            self.zero = torch.zeros((15, SHORTLIST, SHORTLIST), device="cuda", dtype=torch.bfloat16)

    def plan(self, root, logits, tree):
        root, ids, values, bias = self.candidates(root, logits)
        if self.topology == "chain":
            _chain[(1,)](
                root, ids, values, bias, tree, self.parents, SHORTLIST, self.width, num_warps=1
            )
        elif self.topology == "independent":
            check(
                self.planner.propose(
                    *pointers(
                        root, ids, values, self.zero, tree, self.parents, self.nodes, self.edges
                    ),
                    self.width,
                )
            )
        else:
            raise ValueError(self.topology)


@torch.inference_mode()
def run(args):
    args.policies = ["quick4"]
    p, weights = prepare_engine(args)
    try:
        base = variant(p, weights, "quick4", args.pctree)
        generators = {"quick4": base.generate}
        settings = {"quick4": POLICIES["quick4"]}
        for width, topology in ((16, "chain"), (32, "chain"), (32, "independent")):
            q = resize(base, args.work, width, cls=Variable)
            q.original = base
            search = Proposal(q, weights, args.work, width, topology)
            q.capture(search=search, ordered=True, fast_context=True)
            name = f"{topology}{width}"
            generators[name] = q.generate
            settings[name] = {**POLICIES["quick4"], "slots": width, "planner": topology}
        evaluate(
            generators,
            args.suite,
            cases(args.fork, args.model),
            args.offset,
            args.out,
            policies=settings,
        )
        trial = json.loads(args.out.read_bytes())
        check_results(trial)
        for group in trial["groups"].values():
            a, b = (group["rows"][name] for name in ("chain16", "chain32"))
            for x, y in zip(a, b, strict=True):
                if not any(x["lookup_rounds"]) and x["block_lengths"] != y["block_lengths"]:
                    raise ValueError("Chain changed with padding")
    finally:
        p.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--suite", choices=("dev", "mix"), default="mix")
    cli.add_argument("--offset", type=int, default=0)
    opts = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(opts)

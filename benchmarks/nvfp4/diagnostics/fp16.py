"""Isolate numerical changes with an FP16 Qwen target and dense FP16 head.

Replay the same 32-slot search using only FP16 for the target
weights, caches and matrix inputs. Floating point order can still differ
from a one-row forward pass. Measure exact agreement separately.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.forktree import kernels as K
from benchmarks.forktree.benchmark import evaluate
from benchmarks.forktree.data import cases
from benchmarks.forktree.diagnostics.causal import predictions
from benchmarks.forktree.engine import BF, FP, REQUEST, SPAN
from benchmarks.forktree.native import WIDTH
from benchmarks.nvfp4 import spine
from benchmarks.nvfp4.benchmark import POLICIES, parser, prepare_engine
from benchmarks.nvfp4.comparison.protocol import sequence, validate
from benchmarks.nvfp4.engine import Engine
from benchmarks.nvfp4.matrix import library
from benchmarks.nvfp4.output import load_proposal
from benchmarks.nvfp4.search import BucketSearch
from minillm.attention import project, rotate, sdpa
from minillm.layers import mlp
from minillm.model import load_checkpoint
from minillm.runner import Runner


class Half(Engine):
    def _load_target(self):
        m = Runner.from_checkpoint(load_checkpoint(self.model), capacity=SPAN, rmsnorm="triton")
        self.eos = tuple(sorted(m.eos_ids))
        self.embedding, self.norm, self.head = m.model.embedding, m.model.final_norm, m.model.head
        self.layers = m.model.layers
        self.normalize = m.model.normalize
        self.kv16 = self.cache[:72].view(FP).view(36, 2, SPAN, 8, 128)
        if self.head.dtype != FP or any(t.dtype != FP for w, _ in self.layers for t in w.values()):
            raise ValueError("Expected FP16 parameters")

    def _decode_qkv(self, a, sa, rot, slots, keys, values):
        q, k, v = project(a, sa, self.normalize)
        q, k = rotate(q, rot), rotate(k, rot)
        keys.index_copy_(0, slots, k[0])
        values.index_copy_(0, slots, v[0])
        return q

    def forward(self, tokens, positions, slots, *, prefill=False):
        x = F.embedding(tokens, self.embedding)
        rot = [r.index_select(1, positions) for r in self.rot[FP]]
        hidden = []
        paths = None if prefill else K.paths(self.tree)
        for i, (w, sa) in enumerate(self.layers):
            a = self.normalize(x, w["input_layernorm.weight"])
            keys, values = self.kv16[i]
            if prefill:
                q, k, v = project(a, sa, self.normalize)
                q, k = rotate(q, rot), rotate(k, rot)
                n = len(positions)
                keys[:n].copy_(k[0])
                values[:n].copy_(v[0])
                y = sdpa(q, k, v, causal=n > 1).flatten(2)
            else:
                q = self._decode_qkv(a, sa, rot, slots, keys, values)
                y = K.ordered(q, keys, values, slots, self.tree, paths).view(1, WIDTH, 4096)
            x = x + F.linear(y, sa["o_proj.weight"])
            h = self.normalize(x, w["post_attention_layernorm.weight"])
            x = x + mlp(h, w)
            if i in self.features:
                hidden.append(x)
        last = self.normalize(x[:, -1] if prefill else x[0], self.norm)
        ids = F.linear(last, self.head).argmax(-1)
        self._features(
            hidden, slots, [a.index_select(1, positions) for a in self.rot[BF]], prefill=prefill
        )
        return ids

    def prefill(self, prompt):
        n = len(prompt)
        slots = torch.arange(n, device="cuda")
        ids = torch.tensor([prompt], device="cuda")
        first = self.forward(ids, slots, slots, prefill=True)
        self.pos.copy_(torch.arange(n, n + WIDTH, device="cuda"))
        self.lengths[1:].fill_(n + WIDTH)
        self.buf.fill_(self.mask)
        self.buf[0, :1].copy_(first)
        return first.item()

    def _verify(self):
        positions = self.pos[:1] + self.tree[1]
        self.choices = self.forward(self.tree[:1], positions, self.pos)
        if self.device_search:
            self.search.commit(
                self.tree, self.choices, self.pos, self.lengths, self.buf, self.cache, self.eos
            )


def check_chain(args, p):
    """Rescore recorded tokens in linear groups of 32. No speculative commit."""
    p.capture(ordered=True, fast_context=True)
    inputs = cases(args.fork, args.model)
    checks = []
    for path in args.replay:
        data = path.read_bytes()
        trial = json.loads(data)
        if trial["environment"]["model_revision"] != REQUEST["revision"]:
            raise ValueError("Wrong target checkpoint")
        sources = {"half", "halfspine", "reference"} & set(trial["policies"])
        if not sources:
            raise ValueError("Supply a reference or an FP16 tree trial")
        report = {}
        for group, batch in trial["groups"].items():
            for name in sorted(sources):
                rows = batch["rows"][name]
                validate(batch, group, inputs[group], rows)
                count = Counter()
                for case, row in zip(inputs[group], rows, strict=True):
                    ids = sequence(row)
                    actual = predictions(p, case["prompt"], ids)
                    errors = sum(a != b for a, b in zip(ids, actual, strict=True))
                    count.update(
                        requests=1,
                        decisions=len(ids),
                        mismatches=errors,
                        first_token_mismatches=int(actual[0] != ids[0]),
                        identical_replies=int(errors == 0),
                    )
                print(group, name, dict(count))
                report.setdefault(group, {})[name] = count
        checks.append({"source_sha256": hashlib.sha256(data).hexdigest(), "groups": report})
    args.out.write_text(json.dumps(checks, indent=2) + "\n")
    for check in checks:
        for group in check["groups"].values():
            if any(c["mismatches"] for n, c in group.items() if n != "reference"):
                raise ValueError("FP16 verifier disagrees with its linear replay")


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local:
        raise ValueError("Use a new output path and the fitted proposal")
    args.policies = ["draft4"]
    p, w = prepare_engine(args, engine=Half, draft=not args.replay)
    try:
        if args.replay:
            return check_chain(args, p)
        cfg = POLICIES[args.proposal]
        if args.proposal == "spine4":
            p = spine.install(p, args.work)
            search = p.spine.search
            name = "halfspine"
            digest = p.spine.signature
        else:
            p.proposal = load_proposal(
                library(args.work), p.head, p.mapping, args.work, cfg["proposal_rank"]
            )
            search = BucketSearch(
                p.products.lib,
                p.bucket_planner,
                w,
                p.mapping,
                branches=cfg["branches"],
                temperature=cfg["temperature"],
            )
            name = "half"
            digest = p.proposal[2]
        p.draft4 = True
        p.draft_blocks = [b.streamed(parallel=p.spine is not None) for b in p.draft_blocks]
        p.feature4 = p.feature4.streamed()
        p.context4 = p.context4.streamed()
        p.capture(search=search, ordered=True, fast_context=True)
        evaluate(
            {name: p.generate},
            args.suite,
            cases(args.fork, args.model),
            0,
            args.out,
            policies={
                name: {
                    "target": "FP16",
                    "head": "dense FP16",
                    "proposal": args.proposal,
                    "rows": WIDTH,
                }
            },
            extra_metadata={"proposal_sha": digest},
        )
        print("Peak memory in GiB", torch.cuda.max_memory_allocated() / 2**30)
    finally:
        p.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument(
        "--replay", nargs="+", type=Path, help="Check recorded FP16 replies on the fixed-width path"
    )
    cli.add_argument("--proposal", choices=("quick4", "spine4"), default="quick4")
    cli.add_argument("--suite", choices=("dev", "mix", "full", "reserve"), default="mix")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())

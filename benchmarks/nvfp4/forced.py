"""Compare draft coverage on identical FP16 text. This is not an FP16 inference engine.

Run all the real projections, then substitute a saved decision just before
the path walk. Only nodes on the matching prefix can be committed. The
extra gather and first-token override are included in the diagnostic time.
"""

import hashlib
import json
from pathlib import Path

import torch

from benchmarks.forktree.benchmark import MIX, request
from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import REQUEST, SPAN

from .benchmark import CONTROL, POLICIES, parser, prepare_engine, variant
from .comparison.paired import relative, timing
from .comparison.protocol import sequence, validate
from .engine import Engine


def decisions(target, pos, depths):
    # pos[0] is the current input token. Siblings have the same absolute
    # depth but only one can equal the known next token of this prefix.
    return target.index_select(0, pos[:1] + depths + 1)


class Teacher:
    def __init__(self, search):
        self.inner = search
        self.target = torch.zeros(SPAN, device="cuda", dtype=torch.long)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def commit(self, tree, choices, pos, *args):
        forced = decisions(self.target, pos, tree[1])
        self.inner.commit(tree, forced, pos, *args)


class Replay(Engine):
    root = None

    def capture(self, *, search, **options):
        super().capture(search=Teacher(search), **options)

    def prefill(self, prompt):
        actual = super().prefill(prompt)
        if self.root is None:
            return actual
        self.buf[0, :1].fill_(self.root)
        return self.root

    def replay(self, case, saved, limit, *, check_path=False):
        target = sequence(saved)
        n = len(case["prompt"])
        self.root = target[0]
        self.search.target.fill_(self.eos[0])
        self.search.target[n : n + len(target)].copy_(torch.tensor(target, device="cuda"))
        torch.cuda.synchronize()
        row = request(self.generate, case["prompt"], limit)
        if sequence(row) != target:
            raise ValueError("Failed to follow the saved decisions")
        if check_path and any(saved[k] != row[k] for k in ("block_lengths", "lookup_rounds")):
            raise ValueError("Failed to reproduce the original accepted path")
        return row


def summarize(rows):
    counts = [n for row in rows for n in row["block_lengths"]]
    copies = [b for row in rows for b in row["lookup_rounds"]]
    draft = [n for n, copy in zip(counts, copies, strict=True) if not copy]
    if not draft:
        raise ValueError("No model-drafted passes")
    times = timing(rows)
    ms = sum(r["total_ms"] - r["ttft_ms"] for r in rows)
    return {
        "requests": len(rows),
        "decisions_after_prefill": sum(counts),
        "passes": len(counts),
        "copy_passes": sum(copies),
        "decisions_per_pass": sum(counts) / len(counts),
        "accepted_per_draft_pass": sum(draft) / len(draft) - 1,
        "mean_pass_ms_with_override": ms / len(counts),
        "wall_seconds_with_override": times["seconds"],
    }


@torch.inference_mode()
def replay(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if len(set(args.policies)) != len(args.policies) or CONTROL not in args.policies:
        raise ValueError("Use distinct policies, including compact")
    inputs = cases(args.fork, args.model)
    raw = args.reference.read_bytes()
    trial = json.loads(raw)
    if trial["environment"]["model_revision"] != REQUEST["revision"] or trial["policies"] != {
        "reference": None
    }:
        raise ValueError("Expected MiniLLM's FP16 reference")
    check = json.loads(args.check.read_bytes())
    results = {
        "forced": "FP16 reference decisions, including stop IDs",
        "reference_sha": hashlib.sha256(raw).hexdigest(),
        "control_sha": hashlib.sha256(args.check.read_bytes()).hexdigest(),
        "groups": {},
    }
    base, weights = prepare_engine(args, engine=Replay)
    try:
        runners = {name: variant(base, weights, name, args.pctree) for name in args.policies}
        rows = {name: {g: [] for g in MIX} for name in runners}
        for group in MIX:
            batch = trial["groups"][group]
            gold = batch["rows"]["reference"]
            validate(batch, group, inputs[group], gold)
            control = check["groups"][group]
            if control["input_sha"] != digest(inputs[group]) or CONTROL not in control["rows"]:
                raise ValueError("Control requests changed")
            if check["policies"][CONTROL] != POLICIES[CONTROL]:
                raise ValueError("Not the FP8 control")
            # Before measurement, check that forcing compact's own decisions reproduces
            # its original pass boundaries, including the last, potentially partial pass.
            for i in (0, len(gold) // 2, len(gold) - 1):
                runners[CONTROL].replay(
                    inputs[group][i], control["rows"][CONTROL][i], batch["limit"], check_path=True
                )
            for p in runners.values():
                p.replay(inputs[group][0], gold[0], batch["limit"])
            for i, (case, saved) in enumerate(zip(inputs[group], gold, strict=True)):
                start = i % len(runners)
                for name in args.policies[start:] + args.policies[:start]:
                    rows[name][group].append(runners[name].replay(case, saved, batch["limit"]))
                if (i + 1) % 32 == 0:
                    print(group, i + 1, flush=True)
    finally:
        base.close()

    for group, keys in [*((g, [g]) for g in MIX), ("mix", MIX)]:
        table = results["groups"][group] = {}
        for name in args.policies:
            block = [rows[name][k] for k in keys]
            entry = table[name] = summarize([r for b in block for r in b])
            if name != CONTROL:
                stats = relative(block, [rows[CONTROL][k] for k in keys])
                entry["time_ratio_vs_control"] = stats["wall_time_ratio"]
                entry["time_ratio_vs_control_95"] = stats["wall_time_ratio_95"]
            print(group, name, entry)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--check", type=Path, required=True)
    cli.add_argument("--policies", nargs="+", choices=tuple(POLICIES), required=True)
    replay(cli.parse_args())

"""Recheck every generated ID with contiguous causal attention, without a tree or drafter."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.diagnostics.causal import all_ids, predictions
from benchmarks.forktree.engine import REQUEST

from .benchmark import POLICIES, configure, parser, prepare_engine
from .engine import Engine


class DenseHead(Engine):
    """Isolate the approximate shortlist while leaving the hidden states unchanged."""

    def _score(self, last):
        # The production shortlist rerank uses an FP32 dot and rounds
        # to FP16. Compare with a full GEMM, allowing for reduction order.
        return torch.mm(last, self.head.T, out_dtype=torch.float32).half().argmax(dim=-1)


@torch.inference_mode()
def audit(args):
    source = args.source or args.policy
    matching = source == args.policy
    # Only pack the verifier. No draft weights are needed for teacher forcing.
    args.policies = [args.policy]
    inputs = cases(args.fork, args.model, remaining=True)
    if args.dense_head and not POLICIES[args.policy]["target_nvfp4"]:
        raise ValueError("The dense-head diagnostic requires an NVFP4 verifier")
    engine, _ = prepare_engine(args, engine=DenseHead if args.dense_head else Engine, draft=False)
    report = []
    try:
        configure(engine, args.policy, draft=False)
        # predictions() writes a linear chain and advances the cache itself.
        engine.capture(ordered=False, fast_context=True)
        for path in args.files:
            data = path.read_bytes()
            trial = json.loads(data)
            if trial["environment"]["model_revision"] != REQUEST["revision"]:
                raise ValueError("Unexpected Qwen revision")
            if source not in trial["policies"] or trial["policies"][source] != POLICIES.get(source):
                raise ValueError(f"Missing or unexpected policy in {path}")
            if (
                matching
                and engine.basis is not None
                and trial["environment"].get("basis_sha") != engine.basis[2]
            ):
                raise ValueError("Unexpected reduced output projection")
            groups = {}
            for name, batch in trial["groups"].items():
                if batch["input_sha"] != digest(inputs[name]):
                    raise ValueError(f"Changed inputs for {name}")
                counts = Counter()
                for case, row in zip(inputs[name], batch["rows"][source], strict=True):
                    if case["index"] != row["index"]:
                        raise ValueError("Request order changed")
                    expected = all_ids(row)
                    actual = predictions(engine, case["prompt"], expected)
                    wrong = sum(a != b for a, b in zip(expected, actual, strict=True))
                    counts.update(
                        requests=1,
                        decisions=len(expected),
                        mismatches=wrong,
                        first_token_mismatches=int(expected[0] != actual[0]),
                        identical_replies=int(wrong == 0),
                    )
                groups[name] = dict(counts)
                print(name, groups[name], flush=True)
            report.append(
                {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "groups": groups}
            )
    finally:
        engine.close()
    result = {"policy": args.policy, "forced_tokens_from": source, "checks": report}
    if args.dense_head:
        result["dense_head"] = True
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if (
        matching
        and not args.dense_head
        and any(row["mismatches"] for check in report for row in check["groups"].values())
    ):
        raise ValueError("Tree output disagrees with the contiguous verification path")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--policy", choices=[k for k in POLICIES if k != "draft4"], default="both4")
    cli.add_argument(
        "--source",
        choices=["reference", *POLICIES],
        help="Measure prediction agreement at every saved prefix even after a disagreement. Default checks the policy against its own output and requires zero mismatches.",
    )
    cli.add_argument(
        "--dense-head",
        action="store_true",
        help="Compare with an exhaustive FP16 output projection on the same forced prefixes.",
    )
    cli.add_argument("files", nargs="+", type=Path)
    audit(cli.parse_args())

"""Compare llama.cpp DSpark in process. Build the companion C++ binary first."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from benchmarks.nvfp4.comparison.rival import DSREV, HERE, NVREV, REQUEST, STOP

COMMIT = "2bbde6cd123cb9e344cb7fe4f58746c7f28a204d"
TREE_COMMIT = "8aa1aa3ae189539fa4b5fce375824b93f366dba1"
GGUF = "f437082300e3441b3c9247d181dfa1c27fc13eed"
DRAFT7 = "03326e5043815da1f81b109078b2889737c26017"


def mode(branch, tree):
    if tree is None:
        return ("_fork", TREE_COMMIT, []) if branch else ("", COMMIT, [])
    k, n = tree
    if not 1 <= k <= 32 or not 2 <= n <= 256:
        raise ValueError("Invalid tree branching or node budget")
    return (
        f"_pc{k}n{n}",
        TREE_COMMIT,
        [
            "--spec-dspark-pctree",
            "--spec-dspark-pctree-k",
            str(k),
            "--spec-dspark-pctree-n",
            str(n),
        ],
    )


def run(args):
    trials = json.loads((args.path / "data.json").read_bytes())
    revisions = dict(
        line.split("=", 1) for line in (args.models / ".src_sha").read_text().splitlines() if line
    )
    if revisions.get("PRIMARY") != REQUEST["revision"] or (
        args.draft == 7 and revisions.get("DSPARK") != DRAFT7
    ):
        raise ValueError("Expected the pinned GGUF source revisions")
    if any(k not in trials for k in args.groups) or len(set(args.groups)) != len(args.groups):
        raise ValueError("Select distinct groups from data.json")
    warm = [REQUEST["ids"], *json.loads((HERE / "warmup.json").read_bytes())]
    name = f"llama_{args.target}_ds{args.draft}_{args.precision}_k{args.length}_p{args.threshold}"
    suffix, revision, extra = mode(args.fork_chain, args.pctree)
    name += suffix
    args.out.mkdir(parents=True, exist_ok=True)
    files = [args.out / f"{name}.{group}.results.json" for group in args.groups]
    if any(f.exists() for f in files):
        raise FileExistsError("Refusing to overwrite existing measurements")
    if args.length > args.draft or not 0 <= args.threshold < 1 or args.length < 1:
        raise ValueError("Invalid draft length or threshold")
    target = f"Qwen3-8B-{args.target}.gguf"
    draft = (
        f"dspark-Qwen3-8B-{args.precision}.gguf"
        if args.draft == 7
        else ("dspark15.gguf" if args.precision == "BF16" else f"dspark15-{args.precision}.gguf")
    )
    switches = [
        "-c",
        "1152",
        "-np",
        "1",
        "-fa",
        "on",
        "-ngl",
        "99",
        "-ngld",
        "99",
        "-t",
        "3",
        "--spec-type",
        "draft-dspark",
        "--spec-draft-n-max",
        str(args.length),
        "--spec-draft-p-min",
        str(args.threshold),
        *extra,
        "--temp",
        "0",
        "--seed",
        "0",
    ]
    cfg = {
        "source": "ggml-org/Qwen3-8B-GGUF",
        "revision": GGUF,
        "checkpoint_revision": REQUEST["revision"],
        "input_tokenizer_revision": REQUEST["revision"],
        "draft_revision": DSREV if args.draft == 15 else DRAFT7,
        "target": target,
        "draft": draft,
        "switches": switches,
        "server_context": revision,
        "cache_prompt": False,
    }
    if args.target == "NVFP4":
        cfg.update(source="nvidia/Qwen3-8B-NVFP4", revision=NVREV, checkpoint_revision=NVREV)
    command = [
        str(args.exe),
        "-m",
        str(args.models / target),
        "-md",
        str(args.models / draft),
        *switches,
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as engine:

        def generate(prompt, limit):
            print(
                json.dumps({"prompt": prompt, "limit": limit}),
                file=engine.stdin,
                flush=True,
            )
            for line in engine.stdout:
                if line.startswith("QWEN_RESULT "):
                    row = json.loads(line.split(" ", 1)[1])
                    if (revision == TREE_COMMIT) != ("pctree" in row) or row.get(
                        "pctree", False
                    ) != bool(args.pctree):
                        raise ValueError("Unexpected llama.cpp branch or PCTree switch")
                    ids = row.pop("output")
                    terminal = ids.pop() if ids and ids[-1] in STOP else None
                    if (
                        set(ids).intersection(STOP)
                        or len(ids) + int(terminal is not None) > limit
                        or (terminal is None and len(ids) != limit)
                        or row["cached_tokens"]
                        or (terminal is None and row["eos"])
                        or (not row["eos"] and len(ids) + int(terminal is not None) != limit)
                        or row["prompt_length"] != len(prompt)
                    ):
                        raise ValueError(f"Stop or cache mismatch {len(ids)}, {terminal}, {row}")
                    return dict(row, output_ids=ids, terminal_id=terminal)
                print(line.rstrip()[:160])
            raise RuntimeError("llama.cpp did not return token IDs")

        for ids in warm:
            generate(ids, 32)
        for group, out in zip(args.groups, files, strict=True):
            batch = trials[group]
            limit = 128 if group == "short" else 512
            rows = []
            for case in batch:
                rows.append(dict(index=case["index"], **generate(case["prompt"], limit)))
                if len(rows) % 32 == 0:
                    print(name, group, len(rows))
            if not any(r["verifications"] for r in rows):
                raise RuntimeError("Expected DSpark verification steps")
            key = json.dumps([(c["index"], c["prompt"]) for c in batch], separators=(",", ":"))
            result = {
                "engine": name,
                "configuration": cfg,
                "environment": {"packages": {"llama.cpp": revision}},
                "batch_size": 1,
                "thinking": False,
                "prefix_reuse": False,
                "greedy": True,
                "context": 1152,
                "stop_ids": STOP,
                "group": group,
                "input_sha": hashlib.sha256(key.encode()).hexdigest(),
                "limit": limit,
                "rows": rows,
            }
            with out.open("x") as f:
                json.dump(result, f, allow_nan=False)
            rate = 1000 * sum(len(r["output_ids"]) for r in rows) / sum(r["total_ms"] for r in rows)
            print(name, group, "tokens/s", round(rate, 2))
        engine.stdin.close()
        if engine.wait(timeout=90):
            raise RuntimeError("llama.cpp failed at shutdown")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("path", "out", "models", "exe"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument(
        "--target",
        choices=[
            "BF16",
            "Q4_0",
            "Q4_K_S",
            "Q4_K_M",
            "Q8_0",
            "Q3_K_S",
            "IQ4_XS",
            "IQ4_NL",
            "NVFP4",
        ],
        required=True,
    )
    cli.add_argument("--draft", type=int, choices=(7, 15), required=True)
    cli.add_argument("--length", type=int, required=True)
    cli.add_argument("--precision", choices=["BF16", "Q4_0", "Q4_K_M", "Q8_0"], required=True)
    cli.add_argument("--threshold", type=float, default=0.0)
    cli.add_argument("--groups", nargs="+", default=["pilot_instructions", "pilot_math"])
    branch = cli.add_mutually_exclusive_group()
    branch.add_argument(
        "--fork-chain", action="store_true", help="Use the PC fork with trees disabled"
    )
    branch.add_argument("--pctree", type=int, nargs=2, metavar=("BRANCHING", "NODES"))
    run(cli.parse_args())

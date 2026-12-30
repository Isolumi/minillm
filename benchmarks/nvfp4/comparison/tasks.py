"""Unseen Python generation and short, extractive QA with grading after timing."""

import hashlib
import json
import re
import string
import subprocess
from collections import Counter
from pathlib import Path
from statistics import fmean

from benchmarks.forktree.data import digest
from benchmarks.forktree.native import CONTEXT
from benchmarks.forktree.prepare import verify_target
from minillm.tokenizer import encode, tokenizer

from ..benchmark import MODES, parser
from . import paired
from .transfer import entrants, measure

DATA = {
    "humaneval": (
        "openai_humaneval/test-00000-of-00001.parquet",
        "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
    ),
    "squad": (
        "plain_text/validation-00000-of-00001.parquet",
        "8c6646d36bd5a95061e076788cf3161d11f6f3e7d625dac7a83bbed0a49f69f7",
    ),
}


def read(root, group, columns=None):
    import pyarrow.parquet as pq

    name, sha = DATA[group]
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected data for {group}")
    return pq.read_table(path, columns=columns).to_pylist()


def select(records, group, tokenize):
    rows, seen = [], set()
    for i, item in enumerate(records):
        if group == "humaneval":
            text = (
                "Write a complete Python solution. Include any imports, supplied helper functions "
                "and the original function signature. Return only the code in a single fenced "
                "Python block.\n\n```python\n" + item["prompt"] + "\n```"
            )
        else:
            # One question per distinct passage. Take the first that fits, in file order.
            if item["context"] in seen:
                continue
            text = (
                "Answer the question with the shortest exact span from the passage. "
                "Return only that span.\n\nPassage\n"
                + item["context"]
                + "\n\nQuestion\n"
                + item["question"]
            )
        ids = tokenize(text)
        if len(ids) + 512 <= CONTEXT:
            if group == "squad":
                seen.add(item["context"])
            rows.append({"index": i, "prompt": ids})
    return rows


def prepare(args):
    verify_target(args.model)
    tok = tokenizer(args.model)
    inputs = {}
    # Neither tests nor reference answers are loaded by a generator.
    for group, columns in (("humaneval", ["prompt"]), ("squad", ["context", "question"])):
        records = read(args.data, group, columns)
        inputs[group] = select(records, group, lambda s: encode(tok, s))
        print(group, len(inputs[group]), digest(inputs[group]), flush=True)
    return inputs, tok


def normalized(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def answer(text, answers):
    # Normalized exact match and token overlap, maximizing over valid references.
    x = normalized(text)
    y = [normalized(a) for a in answers]
    f1 = max(2 * sum((Counter(x) & Counter(b)).values()) / max(1, len(x) + len(b)) for b in y)
    return int(x in y), f1


def source(reply):
    # No syntax fixes, import injection, additional attempts or answer-dependent retries.
    fence = re.search(r"```(?:python|py)?[ \t]*\r?\n", reply, flags=re.IGNORECASE)
    return reply[fence.end() :].split("```", 1)[0] if fence else reply


def grade_code(args, cases, answers):
    items = []
    for i, case in enumerate(cases):
        items.append(
            {
                "index": i,
                "entry_point": case["entry_point"],
                "test": case["test"],
                "canonical": case["prompt"] + case["canonical_solution"],
                "answers": [source(lines[i]) for lines in answers.values()],
            }
        )
    job = subprocess.run(
        [args.judge, Path(__file__).with_name("wasm.py"), args.guest],
        input="".join(json.dumps(item) + "\n" for item in items),
        text=True,
        capture_output=True,
        check=False,
        timeout=1800,
    )
    if job.returncode:
        raise RuntimeError(job.stderr)
    lines = [json.loads(row) for row in job.stdout.splitlines()]
    if len(lines) != len(cases):
        raise ValueError("Missing WASI results")
    outcomes = dict(zip(answers, zip(*lines, strict=True), strict=True))
    return {k: [int(v == "pass") for v in vs] for k, vs in outcomes.items()}, {
        k: {"outcomes": dict(Counter(vs))} for k, vs in outcomes.items()
    }


def grade_qa(cases, answers):
    scores, detail = {}, {}
    for k, replies in answers.items():
        values = [
            answer(text, case["answers"]["text"]) for text, case in zip(replies, cases, strict=True)
        ]
        scores[k] = [v[0] for v in values]
        detail[k] = {"mean_token_f1": fmean(v[1] for v in values)}
    return scores, detail


def report(args, inputs, tok):
    own, other = args.policy, args.against
    data, evidence = entrants(args, inputs)
    summary = {}
    for group, items in inputs.items():
        original = read(args.data, group)
        cases = [original[row["index"]] for row in items]
        rows = {k: v[group] for k, v in data.items()}
        answers = {
            k: [tok.decode(row["output_ids"], skip_special_tokens=True) for row in r]
            for k, r in rows.items()
        }
        marks, detail = (
            grade_code(args, cases, answers) if group == "humaneval" else grade_qa(cases, answers)
        )
        results = {
            k: {
                **paired.timing(batch),
                **paired.exact(batch, rows["reference"]),
                **detail[k],
                "task": paired.grade([marks[k]], [marks["reference"]]),
            }
            for k, batch in rows.items()
        }
        controls = [k for k in rows if k not in (own, "reference")]

        def graded(name, rows=rows, marks=marks):
            return [[dict(r, passed=m) for r, m in zip(rows[name], marks[name], strict=True)]]

        summary[group] = {
            "fastest": paired.fastest([rows[own]], {k: [rows[k]] for k in controls}),
            "fastest_correct": paired.fastest(
                graded(own), {k: graded(k) for k in controls}, measure="correct"
            ),
            "input_sha": digest(items),
            "results": results,
            "comparison": paired.relative(
                [rows[own]], [rows[other]], marks=list(zip(marks[own], marks[other], strict=True))
            ),
            "decode": paired.decode_budget(rows[own], 2 * results[other]["tokens_s"]),
        }
    return {"groups": summary, "evidence": evidence}


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("mode", choices=("export", "run", "report"))
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--policy", choices=[*MODES, "reference"])
    cli.add_argument("--against")
    for opt in ("local-runs", "external-runs", "fp16-runs"):
        cli.add_argument("--" + opt, nargs="+", type=Path)
    cli.add_argument(
        "--control", action="append", nargs="+", default=[], help="Additional name and result paths"
    )
    cli.add_argument("--judge", type=Path)
    cli.add_argument("--guest", type=Path)
    args = cli.parse_args()
    if args.mode != "export" and not args.policy:
        cli.error("Supply --policy for measurements and comparisons")
    if args.mode == "report" and (
        args.policy == "reference"
        or not all(
            (
                args.against,
                args.local_runs,
                args.external_runs,
                args.fp16_runs,
                args.judge,
                args.guest,
            )
        )
    ):
        cli.error("Report requires candidate, rival, all three trial sets and WASI judge paths")
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data, tok = prepare(args)
    if args.mode == "run":
        measure(args, data, "transfer_tasks")
    else:
        result = data if args.mode == "export" else report(args, data, tok)
        with args.out.open("x") as dest:
            dest.write(
                json.dumps(result, indent=2 if args.mode == "report" else None, allow_nan=False)
                + "\n"
            )

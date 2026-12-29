"""Recreate the pinned inputs and score the two mechanical task checks offline."""

import hashlib
import json
import random
import re
from decimal import Decimal
from pathlib import Path

from minillm.tokenizer import encode, tokenizer

WORK = Path("benchmarks/runs/forktree")
MATH_PREFIX = "Solve this math problem. Show a brief calculation. End with a line of the form '#### <number>' containing only the final numeric answer after the four hash marks. Do not include units there.\n\n"
RULES = {
    "punctuation:no_comma",
    "startend:quotation",
    "startend:end_checker",
    "change_case:english_lowercase",
    "change_case:english_capital",
    "detectable_format:json_format",
    "detectable_format:number_bullet_lists",
}


def grade(case, text):
    text = text.strip()
    if "expected" in case:
        line = text.split("\n")[-1].strip()
        match = re.fullmatch(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\.?", line)
        return bool(match and Decimal(match[1].replace(",", "")) == Decimal(case["expected"]))
    if "tag" not in case:
        return None
    tag = case["tag"]
    if not text:
        return False
    if tag == "punctuation:no_comma":
        return "," not in text
    if tag == "startend:quotation":
        return len(text) >= 2 and text[0] == text[-1] == '"'
    if tag == "startend:end_checker":
        return text.endswith(case["kwargs"]["end_phrase"])
    if tag == "change_case:english_lowercase":
        return text.islower()
    if tag == "change_case:english_capital":
        return text.isupper()
    if tag == "detectable_format:json_format":
        try:
            json.loads(text)
        except ValueError, RecursionError:
            return False
        return True
    if tag == "detectable_format:number_bullet_lists":
        return (
            sum(bool(re.match(r"^\s*[-*+]\s+\S", l)) for l in text.splitlines())
            == case["kwargs"]["num_bullets"]
        )
    raise ValueError(tag)


def digest(rows):
    seq = [(r["index"], r["prompt"]) for r in rows]
    return hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()


def cases(path, model, *, remaining=False):
    import pyarrow.parquet as pq

    tok = tokenizer(model)

    def row(i, text, **other):
        return {"index": i, "prompt": encode(tok, text), **other}

    def lines(p):
        return [json.loads(s) for s in (path / p).read_text().splitlines()]

    short = [row(q["question_id"], q["prompt"][0]) for q in lines("mt/raw/question.jsonl")]
    random.Random(5090).shuffle(short)
    fmt = []
    inst = []
    taken = {tuple(x["prompt"]) for x in short}
    raw = lines("ifeval/ifeval_input_data.jsonl")
    for q in raw:
        tags = q["instruction_id_list"]
        if len(tags) == 1 and tags[0] in RULES:
            item = row(q["key"], q["prompt"], tag=tags[0], kwargs=q["kwargs"][0])
            fmt.append(item)
            taken.add(tuple(item["prompt"]))
    random.Random(5090).shuffle(fmt)
    for q in raw:
        item = row(q["key"], q["prompt"])
        ids = tuple(item["prompt"])
        if ids not in taken and len(ids) <= 640:
            taken.add(ids)
            inst.append(item)
    rng = random.Random(4015090)
    instructions = rng.sample(inst, 128)
    problems = pq.read_table(path / "gsm8k/main/test-00000-of-00001.parquet").to_pylist()

    def problem(i):
        s = problems[i]
        return row(
            i,
            MATH_PREFIX + s["question"],
            expected=s["answer"].split("#### ")[-1].strip().replace(",", ""),
        )

    selected = random.Random(5090).sample(range(len(problems)), 64)
    math64 = [problem(i) for i in selected]
    unique = {tuple(x["prompt"]) for x in math64}
    pool = [i for i in range(len(problems)) if i not in selected]
    math = []
    for i in rng.sample(pool, len(pool)):
        x = problem(i)
        ids = tuple(x["prompt"])
        if ids in unique or len(ids) > 640:
            continue
        math.append(x)
        unique.add(ids)
        if len(math) == 192:
            break
    original = {
        "short": short,
        "instructions": instructions,
        "math": math,
        "math64": math64,
        "format": fmt,
    }
    assert [len(x) for x in original.values()] == [80, 128, 192, 64, 92]
    used = {tuple(x["prompt"]) for rows in original.values() for x in rows}
    assert len(used) == 556
    # Preselected extra cohorts. No prompt from development is reused in either timed mix.
    rng = random.Random(20261229)
    result = dict(original)
    for key, choices, banned, size in [
        ("instructions", [x["key"] for x in raw], instructions + fmt, 96),
        ("math", list(range(len(problems))), math + math64, 144),
    ]:
        excluded = {x["index"] for x in banned}
        prompts = {x["key"]: x["prompt"] for x in raw}
        extra = []
        for i in rng.sample(choices, len(choices)):
            if i in excluded:
                continue
            x = problem(i) if key == "math" else row(i, prompts[i])
            ids = tuple(x["prompt"])
            if len(ids) > 640 or ids in used:
                continue
            extra.append(x)
            used.add(ids)
            if len(extra) == size:
                break
        assert len(extra) == size
        result["dev_" + key] = extra[: size // 3]
        result["reserve_" + key] = extra[size // 3 :]
    if remaining:
        # Keep all old draws intact. Hold back every other unique prompt that
        # fits, with a 40/60 timing mix and the excess math used for grading.
        def unused(items):
            output = []
            for item in items:
                ids = tuple(item["prompt"])
                if ids not in used and len(ids) <= 640:
                    output.append(item)
                    used.add(ids)
            return output

        instructions = unused(row(q["key"], q["prompt"]) for q in raw)
        math = unused(problem(i) for i in range(len(problems)))
        rng = random.Random(20261230)
        rng.shuffle(instructions)
        rng.shuffle(math)
        split = round(1.5 * len(instructions))
        result["fresh_instructions"] = instructions
        result["fresh_math"] = math[:split]
        result["extra_math"] = math[split:]
    return result

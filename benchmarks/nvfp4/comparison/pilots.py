"""Audit the 30 development prompts used to screen competitor configurations."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.forktree.data import WORK, cases, digest
from minillm.tokenizer import DEFAULT_MODEL

from .paired import timing
from .protocol import external, validate

GROUPS = {"instructions": 12, "math": 18}


def portable(x):
    if isinstance(x, dict):
        return {k: portable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [portable(v) for v in x]
    if isinstance(x, str) and x.startswith("/"):
        return Path(x).name
    return x


def summarize(name, directory, prompts):
    sources, scores, settings = {}, {}, None
    rows = []
    for label, inputs in prompts.items():
        group = "pilot_" + label
        raw = (directory / f"{name}.{group}.results.json").read_bytes()
        data = json.loads(raw)
        external(data, name)
        config = data["configuration"]
        if data["group"] != group or (settings is not None and settings != config):
            raise ValueError(f"Inconsistent group or setup for {name}")
        settings = config
        validate(data, group, inputs, data["rows"])
        rows.extend(data["rows"])
        scores[label] = timing(data["rows"])["tokens_s"]
        sources[label] = hashlib.sha256(raw).hexdigest()
    return {
        "tokens_s": timing(rows)["tokens_s"],
        "by_workload": scores,
        "settings": portable(settings),
        "packages": data["environment"]["packages"],
        "sha256": sources,
    }


def pilots(args):
    data = cases(args.fork, args.model)
    inputs = {k: data["dev_" + k][:n] for k, n in GROUPS.items()}
    records = {}
    for directory in args.directories:
        for p in sorted(directory.glob("*.pilot_math.results.json")):
            name = p.name.removesuffix(".pilot_math.results.json")
            if name in records:
                raise ValueError(f"Duplicated pilot {name}")
            records[name] = summarize(name, directory, inputs)
    if not records:
        raise ValueError("No completed pilot pairs")
    return {
        "development_requests": GROUPS,
        "input_sha": {k: digest(v) for k, v in inputs.items()},
        "configurations": dict(sorted(records.items(), key=lambda x: -x[1]["tokens_s"])),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fork", type=Path, default=WORK)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("directories", nargs="+", type=Path)
    args = cli.parse_args()
    result = pilots(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

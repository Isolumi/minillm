"""Collect committed DSpine caches, target decisions and pass boundaries on disjoint training inputs."""

import hashlib
import json
import random
from pathlib import Path

import torch
from safetensors.torch import save_file

from benchmarks.forktree.data import MATH_PREFIX, cases, digest
from benchmarks.forktree.prepare import verify
from minillm.tokenizer import encode, tokenizer

from ..benchmark import POLICIES, parser, prepare_engine, variant

CONTROL = "lean4"
SHARD = 40
PARQUET = "train-00000-of-00001.parquet"
SOURCES = (
    (
        "instructions",
        "data",
        "prompt",
        "",
        "19a16c5f1649d367f69899b3cfadbbeb5ffef91f24e20c6617588bdd87cd3e60",
    ),
    (
        "math",
        "main",
        "question",
        MATH_PREFIX,
        "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    ),
)
PROMPTS = "69a88ef46ba761e748c115aa192b77ee278dbd8eb04d14fff1ac26f4cd1c8458"


def sample(columns, encode_prompt, seen):
    """Preserve the seed and mixing order, independently of the prefix length used for training."""
    rng = random.Random(82452)
    pools = []
    for (name, _, _, prefix, _), items in zip(SOURCES, columns, strict=True):
        pool = []
        for index in rng.sample(range(len(items)), len(items)):
            tokens = encode_prompt(prefix + items[index])
            if not 25 <= len(tokens) <= 310 or tuple(tokens) in seen:
                continue
            seen.add(tuple(tokens))
            pool.append({"group": name, "index": index, "prompt": tokens})
            if len(pool) == 1500:
                break
        if len(pool) < 1500:
            raise ValueError("Insufficient distinct training prompts")
        pools.append(pool)
    rows = []
    for i in range(500):
        batch = pools[0][2 * i : 2 * i + 2] + pools[1][3 * i : 3 * i + 3]
        rng.shuffle(batch)
        rows.extend(batch)
    return rows


def inputs(args):
    import pyarrow.parquet as pq

    known = cases(args.fork, args.model, remaining=True)
    held = {tuple(row["prompt"]) for batch in known.values() for row in batch}
    tok = tokenizer(args.model)
    columns = []
    for name, folder, field, _, sha in SOURCES:
        path = args.data / name / folder / PARQUET
        verify(path, sha)
        columns.append(pq.read_table(path, columns=[field]).column(0).to_pylist())
    rows = sample(columns, lambda text: encode(tok, text), held)
    if digest(rows) != PROMPTS:
        raise ValueError("Unexpected training inputs")
    return {"train": rows[: args.count], **{g: known[g] for g in ("dev_instructions", "dev_math")}}


def record(p, prompt, limit):
    tokens, info = p.generate(prompt, limit)
    steps = info["block_lengths"]
    size = len(prompt) + len(tokens) - 1
    if len(tokens) != sum(steps) + 1 or int(p.pos[0]) != size:
        raise ValueError("Uncommitted prefix")
    # Save only the committed prefix. No sibling from a rejected branch may enter training.
    kv = p.cache[-2 * len(p.dlayers) :, :size].view(torch.bfloat16).view(10, size, 8, 128)
    return {
        "cache": kv.cpu(),
        "answer": torch.tensor(tokens),
        "blocks": torch.tensor(steps, dtype=torch.long),
        "start": torch.tensor([len(prompt)]),
        "length": torch.tensor([len(tokens)]),
    }


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def collect(args):
    if args.local or args.out.exists():
        raise ValueError("Use the calibrated model and a new training directory")
    rows = inputs(args)
    args.out.mkdir(exist_ok=False, parents=True)
    manifest = {
        "control": POLICIES[CONTROL],
        "count": args.count,
        "inputs": digest(rows["train"]),
        "shards": {},
    }
    args.policies = [CONTROL]
    torch.manual_seed(5090)
    base, weights = prepare_engine(args)
    try:
        p = variant(base, weights, CONTROL, args.pctree)
        for group, batch in rows.items():
            limit = 320 if group == "train" else 512
            for i in range(0, len(batch), SHARD):
                queries = batch[i : i + SHARD]
                examples = [record(p, q["prompt"], limit) for q in queries]
                path = args.out / f"{group}-{i:04d}.safetensors"
                data = {
                    k: torch.cat([r[k] for r in examples], dim=int(k == "cache"))
                    for k in examples[0]
                }
                if not torch.isfinite(data["cache"]).all():
                    raise ValueError("Non-finite training cache")
                save_file(data, path, metadata={"inputs": digest(queries)})
                manifest["shards"][path.name] = sha256(path)
                print(path.name, len(data["blocks"]), flush=True)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        base.close()


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--count", type=int, choices=(600, 2000), required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        collect(cli.parse_args())

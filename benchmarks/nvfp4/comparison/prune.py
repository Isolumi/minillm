"""Give stock vLLM the same draft-only vocabulary reduction as MiniLLM.

Only the possible successors shrink. The preceding token always has a Qwen
vocabulary ID, including when it came from a rejected draft, so the input
embedding and Markov input table must stay full sized.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from benchmarks.pctree.parallel import vocabulary

from . import rival
from .stage import write

BASE = "backbone.safetensors"
READOUT = "readout.safetensors"
LEFT = "markov_head.markov_w1.weight"
RIGHT = "markov_head.markov_w2.weight"
HEAD = "lm_head.weight"


def prune(source, size, stops):
    n = source[LEFT].size(0)
    if n != source[RIGHT].size(0) or n != source[HEAD].size(0) or size >= n:
        raise ValueError("Expected two full Markov tables and a full draft head")
    ids = vocabulary(source[LEFT], stops, size)
    # vLLM stores offsets relative to draft IDs. Both output matrices
    # must use the same order as this map.
    return {
        "d2t": ids - torch.arange(size),
        HEAD: source[HEAD].index_select(0, ids),
        RIGHT: source[RIGHT].index_select(0, ids),
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(root, sizes):
    original = root / "flat_dspark"
    src = original / "model.safetensors"
    source = load_file(src)
    config = json.loads((original / "config.json").read_bytes())
    if config["vocab_size"] != rival.VOCAB or len(source[LEFT]) != rival.VOCAB:
        raise ValueError("Expected the original DSpark checkpoint")
    base = {key: w for key, w in source.items() if key not in (HEAD, RIGHT)}
    # Reuse the same immutable backbone across exports.
    body = root / "vocab_dspark.safetensors"
    if body.exists():
        old = load_file(body)
        if old.keys() != base.keys() or any(not torch.equal(old[k], w) for k, w in base.items()):
            raise ValueError("Different shared DSpark backbone")
    else:
        save_file(base, body, metadata={"format": "pt"})
    source_sha, body_sha = digest(src), digest(body)
    for size in sizes:
        dest = root / f"vocab_dspark_{size}"
        readout = prune(source, size, rival.STOP)
        dest.mkdir()
        (dest / BASE).symlink_to(body.resolve())
        save_file(readout, dest / READOUT, metadata={"format": "pt"})
        write(dest / "config.json", {**config, "draft_vocab_size": size})
        mapping = {k: BASE for k in base} | {k: READOUT for k in readout}
        metadata = {"total_size": sum(t.nbytes for t in (base | readout).values())}
        write(dest / "model.safetensors.index.json", {"metadata": metadata, "weight_map": mapping})
        info = {
            "draft_vocab_size": size,
            "selection": "Markov input norm plus both stop IDs",
            "source_sha256": source_sha,
            "body_sha256": body_sha,
            "readout_sha256": digest(dest / READOUT),
        }
        write(dest / "selection.json", info)
        print(size, info["readout_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument(
        "--sizes", type=int, nargs="+", choices=rival.REDUCED, default=rival.REDUCED
    )
    args = parser.parse_args()
    export(args.path, args.sizes)

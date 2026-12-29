"""Pin the public DSpark checkpoint. Read only JSON and safetensors."""

import argparse
from pathlib import Path

from benchmarks.forktree.prepare import verify

MODEL = "ernie-research/DCore-DSpark-Qwen3-8B-Budget16"
REVISION = "8429d5d3d08f094eaff98bc6f542c96df82bf0a9"
WORK = Path("benchmarks/runs/pctree")
HASHES = {
    "config.json": "2322e2cfba61ca2ec9acbfa5dc169a1f644df32d2ad8ba6e433aa0bf4fa0c3cb",
    "model.safetensors": "d2772d0f8f557c0f1347de78aa49b1169198d5b2cda9441abacfd47de89f8863",
}


def prepare(work, *, offline=False):
    from huggingface_hub import hf_hub_download

    path = work / "dspark"
    for name, sha in HASHES.items():
        if not (path / name).exists() and not offline:
            hf_hub_download(MODEL, name, revision=REVISION, token=False, local_dir=path)
        verify(path / name, sha)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print("Verified", prepare(args.work, offline=args.offline))

"""Download public, revision-pinned inputs. Never load executable model or pickle code."""

import argparse
import hashlib
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCES = {
    "dflash": ("z-lab/Qwen3-8B-DFlash-b16", "9b41424b7109f9c5413454f481b09a82b85333f4", "model"),
    "q35": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "model"),
    "mt": ("HuggingFaceH4/mt_bench_prompts", "e3a795c5e9a82ee40611c416b8a7786c73198991", "dataset"),
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "dataset"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "dataset"),
}
TARGET = {
    "model-00001-of-00005.safetensors": "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
    "model-00002-of-00005.safetensors": "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
    "model-00003-of-00005.safetensors": "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
    "model-00004-of-00005.safetensors": "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
    "model-00005-of-00005.safetensors": "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}
CHECKSUMS = {
    "dflash/config.json": "9834d608c9ca53d5548b415471ae9e8ebc9aab6cedfc2a7af95b6bd097373102",
    "dflash/model.safetensors": "c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080",
    "q35/tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "mt/raw/question.jsonl": "420ae1d63cbf0f499d8afc3b28d86714e77f13e44c133eedf942ed16c544dd34",
    "ifeval/ifeval_input_data.jsonl": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
    "gsm8k/main/test-00000-of-00001.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "ngram_counts.npz": "2e6e659b0d61cd898d0bc1a9ab4d2cdec5f269f332de2e6dbef2021c499d948a",
}
TABLE = "https://github.com/Perseus037/DForkTree/releases/download/v0.1.0/ngram_counts.npz"


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected file contents for {path}")


def verify_files(files):
    """Check independent shards concurrently. Each worker streams just one file."""
    with ThreadPoolExecutor(max_workers=6) as workers:
        checks = [workers.submit(verify, path, sha) for path, sha in files]
        for check in checks:
            check.result()


def verify_target(model):
    verify_files((model / key, sha) for key, sha in TARGET.items())


def prepare(work, *, offline=False):
    from huggingface_hub import hf_hub_download

    work.mkdir(exist_ok=True, parents=True)
    for key, sha in CHECKSUMS.items():
        dest = work / key
        if not dest.exists() and not offline:
            if key == "ngram_counts.npz":
                tmp = dest.with_suffix(".part")
                with urllib.request.urlopen(TABLE, timeout=90) as stream, tmp.open("wb") as f:
                    shutil.copyfileobj(stream, f)
                verify(tmp, sha)
                tmp.replace(dest)
            else:
                name, filename = key.split("/", 1)
                repo, rev, kind = SOURCES[name]
                hf_hub_download(
                    repo, filename, repo_type=kind, revision=rev, local_dir=work / name, token=False
                )
        verify(dest, sha)


if __name__ == "__main__":
    from .data import WORK

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.work, offline=args.offline)
    print(f"Verified all inputs in {args.work}")

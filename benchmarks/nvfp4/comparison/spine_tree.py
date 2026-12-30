"""Use the separately installed, patched SGLang DSpine tree on a single request."""

import hashlib
import json
import os
from importlib.util import find_spec
from pathlib import Path

REVISION = "ca30268c7daf22061c4e224c6aeb1aca3fd2b6c7"
PLUGIN = "75cade7ab0307fc2daac8eda95337705226b217e"
SOURCE_SHA = "203eff302e8e239284eb85ce2c1d98c6ba4c931352ecaba2aa7b1a760a416189"
PATCH_SHA = "9fb9639a6f75645a19e9003594456d862cbce95ebc0780c29a261884cc852ac2"
WIDTHS = (32, 48, 64)


def verify(source):
    """The glue imports Python and compiles CUDA directly from the draft directory."""
    digest = hashlib.sha256()
    for path in [source / "config.json", *sorted((source / "tree").glob("*/*.py"))]:
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected DSpine tree revision")


def check_install():
    """Environment variables alone would silently measure the unmodified chain plugin."""
    digest = hashlib.sha256()
    for name in (
        "sglang_dspine/runtime/worker.py",
        "sglang/srt/speculative/dflash_worker_v2.py",
        "sglang/srt/speculative/dflash_utils.py",
        "sglang/srt/layers/attention/flashinfer_backend.py",
        "flashinfer/data/include/flashinfer/attention/prefill.cuh",
    ):
        package, relative = name.split("/", 1)
        spec = find_spec(package)
        if spec is None or not spec.origin:
            raise ValueError(f"Missing {package} in the SGLang tree environment")
        location = Path(spec.origin).parent / relative
        digest.update(hashlib.sha256(location.read_bytes()).digest())
    if digest.hexdigest() != PATCH_SHA:
        raise ValueError("Expected the pinned SGLang, DSpine and FlashInfer tree patches")


def stage(path, nodes):
    """Change the public draft block size and link the unmodified Tencent tensors."""
    if nodes not in WIDTHS:
        raise ValueError("Unsupported DSpine tree width")
    source = path / "spine_tree"
    verify(source)
    config = json.loads((source / "config.json").read_bytes())
    config["block_size"] = nodes
    original = path / "dspine"
    old = json.loads((original / "config.json").read_bytes())
    old.update(block_size=nodes, architectures=config["architectures"])
    if old != config:
        raise ValueError("Tree checkpoint does not match the Tencent draft")
    dest = path / f"dspine_tree_{nodes}"
    dest.mkdir(exist_ok=True)
    target = dest / "config.json"
    if not target.exists():
        with target.open("x") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
    if json.loads(target.read_bytes()) != config:
        raise ValueError("Existing tree configuration has changed")
    weights = original / "model.safetensors"
    linked = dest / weights.name
    if not linked.exists():
        linked.symlink_to(weights.resolve(strict=True))
    if not linked.samefile(weights):
        raise ValueError("Tree and chain must use the same draft tensors")
    return dest


def enable(path, nodes):
    """Configure the public greedy tree path before importing the SGLang plugin."""
    if any(k.startswith("RDF2_") for k in os.environ):
        raise ValueError("Launch each tree configuration in a fresh environment")
    check_install()
    draft = stage(path, nodes)
    env = {
        "RDF2_TABLE": "factored",
        "RDF2_TREE_SPEC": f"{nodes}:31",
        "RDF2_TREE_DIR": str((path / "spine_tree/tree/p4tree_t1").resolve()),
    }
    os.environ.update(env)
    return {
        "speculative_draft_model_path": str(draft),
        "speculative_num_draft_tokens": nodes,
        "attention_backend": "flashinfer",
        "cuda_graph_bs_decode": [1],
    }, env

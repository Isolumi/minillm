"""Switch between two reduced DSpark vocabularies inside one captured vLLM instance.

This is a diagnostic on 30 pilot prompts. The main comparison always uses
normal launches. A separate vLLM process can compile a different graph even
when the target weights stay the same.
"""

import argparse
import hashlib
import json
from pathlib import Path

from . import rival


def exchange(worker, previous, replacement):
    """Replace only the two successor tables and the draft-to-target map."""
    import torch
    from safetensors.torch import load_file

    if not hasattr(worker, "model_runner"):
        worker = worker.worker
    spec = worker.model_runner.speculator
    model = spec.model
    tensors = {
        "lm_head.weight": model.lm_head.weight,
        "markov_head.markov_w2.weight": model.model.markov_head.markov_w2.weight,
        "d2t": model.draft_id_to_target_id,
    }
    with torch.inference_mode():
        old, new = load_file(previous), load_file(replacement)
        for key, live in tensors.items():
            if live.dtype != old[key].dtype or not torch.equal(live.cpu(), old[key]):
                raise ValueError(f"Unexpected original DSpark parameter {key}")
            if new[key].shape != live.shape or new[key].dtype != live.dtype:
                raise ValueError(f"Changed DSpark shape or dtype for {key}")
        for key, live in tensors.items():
            live.copy_(new[key])
        if spec._d2t_scatter_index is not None:
            offsets = tensors["d2t"]
            spec._d2t_scatter_index.copy_(
                torch.arange(len(offsets), device=offsets.device) + offsets
            )
            spec._draft_scatter_buf.fill_(-torch.inf)
        torch.cuda.synchronize()
    return [t.data_ptr() for t in tensors.values()]


def matches(rows, other):
    replies = first = 0
    for a, b in zip(rows, other, strict=True):
        if a["index"] != b["index"]:
            raise ValueError("Changed prompt order")
        x, y = (r["output_ids"] + [r["terminal_id"]] for r in (a, b))
        first += x[0] == y[0]
        replies += x == y
    return {"first": first, "replies": replies}


def run(path, size, joint):
    groups = ("pilot_instructions", "pilot_math")
    data = json.loads((path / "data.json").read_bytes())
    prompts = [p for group in groups for p in data[group]]
    files = {}
    selections = {}
    for mode in (False, True):
        directory = path / f"vocab_dspark_{rival.draft_suffix(size, mode)}"
        files[mode] = directory / "readout.safetensors"
        meta = json.loads((directory / "selection.json").read_bytes())
        with files[mode].open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if meta["readout_sha256"] != sha or meta.get("joint_ranking", False) != mode:
            raise ValueError("Draft selection does not match output tables")
        selections[mode] = meta
    for field in ("source_sha256", "body_sha256", "draft_vocab_size"):
        if selections[False][field] != selections[True][field]:
            raise ValueError(f"Different draft {field}")

    generate, _, llm = rival.load(
        path,
        15,
        "fp8",
        variant="noasync",
        lm_head="nv4",
        draft_vocab=size,
        joint_ranking=joint,
    )
    rows = []
    result = []
    previous = joint
    addresses = None
    warm = [rival.REQUEST["ids"], *json.loads((rival.HERE / "warmup.json").read_bytes())]
    for i, mode in enumerate((joint, not joint, not joint, joint)):
        addrs = llm.collective_rpc(exchange, args=(str(files[previous]), str(files[mode])))
        if addresses is not None and addrs != addresses:
            raise ValueError("Recaptured draft storage")
        addresses, previous = addrs, mode
        for prompt in warm:
            generate(prompt, 32)
        current = rival.measure(prompts, 512, generate)
        rows.append(current)
        result.append(
            {
                "joint_ranking": mode,
                "visible_tokens": sum(len(t["output_ids"]) for t in current),
                "wall_ms": sum(t["total_ms"] for t in current),
                "matches_first_run": matches(current, rows[0]),
                "matches_same_draft": matches(current, rows[3 - i]) if i >= 2 else None,
            }
        )
        print(result[-1], flush=True)
    return {
        "inputs_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
        "requests": len(prompts),
        "initial_joint_ranking": joint,
        "selections": list(selections.values()),
        "runs": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--draft-vocab", type=int, default=32768, choices=rival.REDUCED)
    cli.add_argument("--joint-ranking", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    results = run(args.path.resolve(), args.draft_vocab, args.joint_ranking)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")

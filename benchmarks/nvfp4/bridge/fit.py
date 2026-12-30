"""Train the draft bridge and optionally the mask embeddings offline."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from minillm.tokenizer import DEFAULT_MODEL

from ..benchmark import POLICIES, WORK
from .data import CONTROL, SHARD, sha256
from .model import Proposer
from .prefixes import Prefixes

TEMPERATURE = 1.4
TRAINING = {
    600: "ec669e1cfbf1f122e6fe1d865996f8b33ef55eeea2d850b3a1ea51efc353c45c",
    2000: "c224abada9d9f27ce6eadc4fdbd729bdde6dcfe837c130b83a3896c39974bfa7",
}


def datasets(path):
    plan = json.loads((path / "manifest.json").read_bytes())
    count = plan["count"]
    if (
        plan["control"] != POLICIES[CONTROL]
        or count not in TRAINING
        or plan["inputs"] != TRAINING[count]
    ):
        raise ValueError("Unexpected training inputs or teacher configuration")
    names = [f"train-{i:04d}.safetensors" for i in range(0, count, SHARD)]
    valid = [
        "dev_instructions-0000.safetensors",
        "dev_math-0000.safetensors",
        "dev_math-0040.safetensors",
    ]
    if {k: sha256(path / k) for k in names + valid} != plan["shards"]:
        raise ValueError("Unexpected training data")
    return count, Prefixes([path / k for k in valid]), Prefixes([path / k for k in names])


def weights(examples, decay):
    # Within the first 15 proposed positions, emphasize decisions Qwen actually
    # reached, especially the edge where the draft first missed.
    steps = examples.steps[:, None]
    offset = torch.arange(examples.keep.shape[1], device=steps.device)
    reached = offset < steps
    last = (offset + 1 == steps) & examples.keep
    weight = examples.keep.float() * torch.exp(-decay * offset)
    weight = weight * (0.12 + 0.88 * reached + 0.36 * last)
    return weight.flatten() / weight.sum().clamp_min(1)


@torch.no_grad()
def derivative(hidden, head, batch, decay, chunk=384):
    """Stream the vocabulary-sized cross entropy gradient in short chunks."""
    flat = hidden.flatten(0, 1)
    grad = torch.empty_like(flat)
    scale = weights(batch, decay)
    ids = batch.target.flatten()
    for j in range(0, len(flat), chunk):
        ix = slice(j, j + chunk)
        logits = (flat[ix] @ head.T).float() / TEMPERATURE
        probs = logits.softmax(1)
        targets = ids[ix, None]
        probs.scatter_add_(1, targets, torch.full_like(targets, -1.0, dtype=torch.float32))
        probs.mul_(scale[ix, None] / TEMPERATURE)
        grad[ix] = probs.to(head.dtype) @ head
    return grad.view_as(hidden)


@torch.no_grad()
def validate(net, dataset):
    """Use development loss on reached edges to select the checkpoint."""
    net.eval()
    count = correct = loss = 0.0
    for batch in dataset.batches():
        hidden = net(batch).flatten(0, 1)
        labels = batch.target.flatten()
        index = torch.arange(batch.keep.shape[1], device=labels.device)
        valid = (batch.keep & (index < batch.steps[:, None])).flatten()
        for j in range(0, len(hidden), 384):
            ix = slice(j, j + 384)
            mask = valid[ix]
            logits = (hidden[ix] @ net.unembed.T).float() / TEMPERATURE
            target = logits.gather(1, labels[ix, None])
            loss = loss + (mask * (torch.logsumexp(logits, 1) - target.flatten())).sum()
            correct = correct + (mask & ~(logits > target).any(1)).sum()
            count = count + mask.sum()
    return {"count": int(count), "correct": int(correct), "mean_loss": float(loss / count)}


def fit(args):
    if args.out.exists() or args.out.with_suffix(".json").exists():
        raise FileExistsError(args.out)
    if not 0 < args.rate < 0.001 or not 0 <= args.decay < 1 or not 1 <= args.epochs <= 10:
        raise ValueError("Invalid schedule")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(5090)
    net = Proposer(args.work, args.model, learn_masks=args.learn_masks)
    count, dev, train = datasets(args.data)
    baseline = validate(net, dev)
    print("before", baseline, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.rate, fused=True, weight_decay=0.025)
    best_loss = math.inf
    log = []
    for epoch in range(args.epochs):
        net.train()
        for batch in train.batches(5090 + epoch):
            opt.zero_grad(set_to_none=True)
            hidden = net(batch)
            hidden.backward(derivative(hidden, net.unembed, batch, args.decay))
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, foreach=True)
            opt.step()
        report = validate(net, dev)
        print("epoch", epoch + 1, report, flush=True)
        log.append(report)
        if not math.isfinite(report["mean_loss"]):
            raise ValueError("Invalid loss")
        if report["mean_loss"] <= best_loss:
            best_loss = report["mean_loss"]
            selected = epoch + 1
            checkpoint = {k: t.detach().cpu().contiguous() for k, t in net.merged().items()}
        opt.param_groups[0]["lr"] = args.rate * max(
            0.2, math.cos((epoch + 1) * math.pi / (2 * args.epochs))
        )
    result = {
        "prompt_sha": TRAINING[count],
        "training_requests": count,
        "teacher": CONTROL,
        "epochs": args.epochs,
        "rate": args.rate,
        "decay": args.decay,
        "learn_masks": args.learn_masks,
        "initial": baseline,
        "development": log,
        "selected": selected,
        "passes": len(train.rows),
        "manifest_sha": sha256(args.data / "manifest.json"),
    }
    save_file(checkpoint, args.out)
    result["checkpoint_sha"] = sha256(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=WORK)
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--rate", type=float, default=0.000025)
    cli.add_argument("--decay", type=float, default=0.06)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--learn-masks", action="store_true")
    fit(cli.parse_args())

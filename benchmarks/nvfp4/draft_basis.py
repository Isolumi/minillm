"""Fit a smaller DSpark proposal head on the same 60 development prompts."""

import hashlib
import json

import torch
from safetensors.torch import save_file

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.kernels import draft_norm

from .benchmark import parser, prepare_engine, variant
from .calibration import SPLIT
from .output import factors


def mix_columns(a):
    # Orthogonal Hadamard blocks spread high-variance components across
    # the same 16 channels that share an NVFP4 scale.
    h = torch.ones((1, 1), dtype=a.dtype, device=a.device)
    for _ in range(4):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (a.reshape(-1, 16) @ (h / 4)).reshape_as(a)


def balanced_factors(hidden, weight, rank):
    x = hidden.float().clone()
    x[:, :4] *= 1.5
    a, b = factors(x.flatten(0, 1), weight, rank)
    feat = hidden.flatten(0, 1).float() @ a
    rms = feat.square().mean(0).sqrt().clamp_min_(1e-7)
    balance = (rms / rms[rank // 2]).sqrt()
    return mix_columns(a / balance), mix_columns(b * balance)


class Record:
    def __init__(self, graph, buffer):
        self.graph = graph
        self.buffer = buffer
        self.snapshots = []

    def replay(self):
        self.graph.replay()
        self.snapshots.append(self.buffer.clone())


def collect(base, weights, args):
    buffer = torch.empty((15, 4096), dtype=torch.bfloat16, device="cuda")
    project = base.draft_head4.norm

    def capture(x, w):
        buffer.copy_(draft_norm(x, w)[0])
        return project(x, w)

    base.draft_head4.norm = capture
    p = variant(base, weights, "fused4", args.pctree)
    p.draft_graph = Record(p.draft_graph, buffer)
    inputs = cases(args.fork, args.model)
    signatures = {}
    for g, limit in SPLIT.items():
        output = []
        rows = inputs[g][:limit]
        for case in rows:
            ids, info = p.generate(case["prompt"], 512)
            output.append([case["index"], ids, info["block_lengths"]])
        signatures[g] = {
            "requests": len(rows),
            "input": digest(rows),
            "decisions": hashlib.sha256(
                json.dumps(output, separators=(",", ":")).encode()
            ).hexdigest(),
        }
    return torch.stack(p.draft_graph.snapshots), signatures


@torch.inference_mode()
def fit(args):
    args.policies = ["fused4"]
    base, weights = prepare_engine(args)
    try:
        hidden, signatures = collect(base, weights, args)
        a, b = balanced_factors(hidden, base.head.index_select(0, base.mapping), 2048)
        amax = 2 * (hidden.float() @ a).abs().amax()
        save_file(
            {
                "project": a.bfloat16().cpu().contiguous(),
                "dual": b.half().cpu().contiguous(),
                "amax": amax.cpu(),
            },
            args.out,
            metadata={"blocks": str(len(hidden)), "sources": json.dumps(signatures)},
        )
        print("blocks", len(hidden), "amax", amax.item(), signatures)
    finally:
        base.close()


if __name__ == "__main__":
    fit(parser(__doc__).parse_args())

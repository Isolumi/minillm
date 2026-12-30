"""Construct the masked parallel draft inputs at the start of every observed pass."""

from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file

DEPTH = 16


def boundaries(start, answers, steps):
    """Map each live pass to its remaining targets, including its final Qwen decision."""
    used = 0
    for count in steps:
        if not 1 <= count <= 32 or used + count >= answers:
            raise ValueError("Invalid number of committed tokens")
        yield (start, used, answers - used - 1, count)
        used += count
    if used + 1 != answers:
        raise ValueError("Missing committed tokens")


def windows(rows, length, real, tokens):
    """Rows may be padded for the matrix kernels. Padding cannot generate a training signal."""
    offset, start, step, remain, hops = rows.unbind(-1)
    device = rows.device
    pos = torch.arange(DEPTH, device=device)
    prefix = start + step
    seq = tokens[(offset + step)[:, None] + pos]
    keep = (pos[None, :] < remain[:, None]) & (
        torch.arange(len(rows), device=device)[:, None] < real
    )
    context = torch.arange(length, device=device)[None, :]
    active = context < prefix[:, None]
    gather = torch.where(active, context + offset[:, None], 0)
    mask = torch.cat(
        (
            active[:, None, :].expand(-1, DEPTH, -1),
            (pos[None, :] <= pos[:, None])[None].expand(len(rows), -1, -1),
        ),
        dim=2,
    )
    return SimpleNamespace(
        root=seq[:, 0],
        prev=seq[:, :-1],
        target=seq[:, 1:],
        keep=keep[:, :-1],
        steps=hops,
        positions=prefix[:, None] + pos,
        indices=gather.flatten(),
        mask=mask[:, None, None],
    )


class Prefixes:
    def __init__(self, files):
        size = 0
        for path in files:
            with safe_open(path, framework="pt") as f:
                size += f.get_slice("cache").get_shape()[1]
        self.cache = torch.empty((10, size, 8, 128), device="cuda", dtype=torch.bfloat16)
        self.tokens = torch.zeros((size + DEPTH,), device="cuda", dtype=torch.long)
        samples = []
        offset = 0
        for path in files:
            data = load_file(path)
            steps = iter(data["blocks"].tolist())
            pos = 0
            start = offset
            cache = data["cache"]
            if cache.dtype != torch.bfloat16 or cache.shape != (10, cache.shape[1], 8, 128):
                raise ValueError("Invalid KV cache")
            self.cache[:, offset : offset + cache.shape[1]].copy_(cache)
            for count, n in zip(data["length"].tolist(), data["start"].tolist(), strict=True):
                if not 1 <= n <= 640 or not 1 <= count <= 512:
                    raise ValueError("Unexpected request length")
                counts = []
                used = 0
                while used + 1 < count:
                    step = next(steps, 0)
                    if not 1 <= step <= 32:
                        raise ValueError("Missing pass")
                    counts.append(step)
                    used += step
                samples.extend((offset, *entry) for entry in boundaries(n, count, counts))
                self.tokens[offset : offset + count].copy_(data["answer"][pos : pos + count])
                offset += n + count - 1
                pos += count
            if (
                pos != len(data["answer"])
                or offset != start + cache.shape[1]
                or next(steps, None) is not None
            ):
                raise ValueError("Training cache does not match the trace")
        self.rows = torch.tensor(samples)
        self.sizes = self.rows[:, 1] + self.rows[:, 2]

    def batches(self, seed=5090, batch=64):
        # Keep similar KV lengths together, then permute the order of batches.
        rng = torch.Generator().manual_seed(seed)
        rows = torch.randperm(len(self.rows), generator=rng)
        rows = rows[(self.sizes[rows] // 96).argsort(stable=True)]
        batches = rows.split(batch)
        for k in torch.randperm(len(batches), generator=rng).tolist():
            indices = batches[k]
            real = len(indices)
            pad = -real % 8
            if pad:
                indices = torch.cat((indices, indices[:1].repeat(pad)))
            length = int((self.sizes[indices].max() + 31) // 32) * 32
            x = windows(self.rows[indices].cuda(), length, real, self.tokens)
            x.cache = self.cache
            yield x

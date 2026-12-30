"""Differentiate through five fixed DSpine layers. Fit the bridge and optional depth-specific mask rows."""

import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from benchmarks.forktree.engine import BF, FP
from benchmarks.forktree.prepare import verify, verify_target
from minillm.attention import angles, rotate

from ..diagnostics.layout import row_major
from ..matrix import Matrix, library
from ..spine import DEPTH, HASHES


def decode(matrix):
    """The backward pass uses the weights represented by the actual four-bit tiles."""
    bits, scales = row_major(*matrix.w)
    code = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=bits.device
    )

    def part(b, s):
        idx = torch.stack((b & 15, b >> 4), -1).view(b.size(0), -1, 16)
        return (
            (code[idx.long()] * s.float().unsqueeze(-1) * matrix.weight_scale)
            .reshape(b.size(0), -1)
            .to(BF)
        )

    return torch.cat([part(b, s) for b, s in zip(bits.split(512), scales.split(512), strict=True)])


class Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, matrix):
        # Match the reduction order at inference. Within the batch, each group of
        # 32 rows reuses the native SM120 matrix product on the current stream.
        flat = x.reshape(-1, matrix.k).contiguous()
        ctx.save_for_backward(matrix.floating)
        ctx.dtype = x.dtype
        y = torch.cat([matrix.project(piece)[0] for piece in flat.split(32)])
        return y.view(*x.shape[:-1], matrix.n)

    @staticmethod
    def backward(ctx, dy):
        # Straight-through approximation for quantization and rounding.
        (weight,) = ctx.saved_tensors
        return (dy.to(BF) @ weight).to(ctx.dtype), None


def norm(x, gain):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1.0e-6)).to(BF) * gain


def attention(z, layer, rot, batch, i):
    b, d = z.shape[:2]
    q, k, v = z.view(b, d, 48, 128).split([32, 8, 8], 2)
    q = rotate(norm(q, layer.q), rot)
    k = rotate(norm(k, layer.k), rot)

    def append(j, rows):
        x = batch.cache[2 * i + j].index_select(0, batch.indices).view(b, -1, 8, 128)
        return torch.cat([x, rows], dim=1).transpose(1, 2)

    key, value = append(0, k), append(1, v)
    query = q.view(b, d, 8, 4, 128).permute(0, 2, 3, 1, 4).reshape(b, 8, 4 * d, 128)
    score = (query @ key.transpose(-2, -1)).float().view(b, 8, 4, d, -1) * (128**-0.5)
    probs = score.masked_fill(~batch.mask, -torch.inf).softmax(-1).view(b, 8, 4 * d, -1).to(BF)
    return (probs @ value).view(b, 32, d, 128).transpose(1, 2).reshape(b, d, 4096)


def layer_weights(raw, index, lib):
    def read(name):
        return raw[f"layers.{index}.{name}"].cuda()

    def product(peak, *names):
        w = torch.cat([read(name + ".weight") for name in names]).half()
        m = Matrix(lib, w, 32, peak).streamed(parallel=len(names) != 2)
        m.floating = decode(m)
        return m

    return SimpleNamespace(
        qkv=product(96, *["self_attn." + z + "_proj" for z in "qkv"]),
        out=product(96, "self_attn.o_proj"),
        gate=product(96, "mlp.gate_proj", "mlp.up_proj"),
        down=product(640, "mlp.down_proj"),
        before=read("input_layernorm.weight"),
        after=read("post_attention_layernorm.weight"),
        q=read("self_attn.q_norm.weight"),
        k=read("self_attn.k_norm.weight"),
    )


class Proposer(nn.Module):
    def __init__(self, work, model, *, learn_masks=False):
        super().__init__()
        verify_target(model)
        for file, sha in HASHES.items():
            verify(work / "spine" / file, sha)
        files = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]

        def qwen(key):
            with safe_open(model / files[key], "pt") as f:
                return f.get_tensor(key).to("cuda", FP).to(BF)

        self.embed = qwen("model.embed_tokens.weight")
        self.unembed = qwen("lm_head.weight")
        self.mask = json.loads((work / "spine/config.json").read_bytes())["dflash_config"][
            "mask_token_id"
        ]
        self.rot = [v[0] for v in angles(torch.arange(1216, device="cuda"), BF)]
        raw = load_file(work / "spine/model.safetensors")
        lib = library(work)
        self.layers = [layer_weights(raw, i, lib) for i in range(5)]
        bridge = {
            k.split(".", 1)[1]: v.to("cuda", BF)
            for k, v in raw.items()
            if k.startswith("selected_prefix_bridge.")
        }
        self.books = bridge["codebook"]
        self.reads = torch.cat([bridge["early_read_weights"], bridge["read_weight"][None]])
        self.packed = torch.cat(
            [bridge[name + ".weight"] for name in ("gate", "predecessor_gate", "prev")]
        )
        self.writes = bridge["feature_write_weights"]
        self.bias = bridge["gate.bias"]
        self.final = raw["norm.weight"].cuda()
        self.delta = nn.ParameterDict()
        params = ["writes", "bias"]
        if learn_masks:
            self.masking = self.embed[self.mask].expand(DEPTH, -1)
            params.append("masking")
        for key in params:
            self.delta[key] = nn.Parameter(
                torch.zeros_like(getattr(self, key), dtype=torch.float32)
            )

    def merged(self):
        # Use a larger update for the mask embeddings. Unseen depths have
        # zero gradient and retain the checkpoint's original mask vector.
        return {
            key: (getattr(self, key).float() + value * (1.8 if key == "masking" else 1)).to(BF)
            for key, value in self.delta.items()
        }

    def forward(self, batch):
        b, d = batch.positions.shape
        params = self.merged()
        masks = params.get("masking", self.embed[self.mask].expand(DEPTH, -1))
        x = torch.cat([self.embed[batch.root, None], masks[None, : d - 1].expand(b, -1, -1)], dim=1)
        root = self.books[batch.root] * 32.0
        rot = [v[batch.positions] for v in self.rot]
        for i, layer in enumerate(self.layers):
            z = Product.apply(norm(x, layer.before), layer.qkv).to(BF)
            y = attention(z, layer, rot, batch, i)
            x = x + Product.apply(y, layer.out).to(BF)
            up = Product.apply(norm(x, layer.after), layer.gate)
            u, v = up.chunk(2, -1)
            x = x + Product.apply(F.silu(u) * v, layer.down).to(BF)
            rms = x.float().square().mean(-1, keepdim=True).clamp_min(1.2e-38).sqrt()
            unit = (x.float() / (rms + 1.0e-6)).to(BF)
            h = F.linear(unit[:, 1:], self.reads[i])
            code = (F.normalize(h.float(), dim=-1, eps=1.0e-6) * 32.0).to(BF)
            terms = F.linear(torch.cat([root[:, None], code], dim=1), self.packed)
            q = terms[:, 1:, :512].float() + params["bias"].float()
            # Only the last bridge scores an edge under a specified parent. During
            # training use the observed parent. During search all parents compete.
            last = i == len(self.layers) - 1
            prior = (
                F.linear(self.books[batch.prev] * 32.0, self.packed[512:])
                if last
                else terms[:, :-1, 512:]
            )
            key, value = prior.float().chunk(2, -1)
            msg = (torch.sigmoid(q + key) * value).to(BF)
            delta = F.linear(msg, params["writes"][i])
            if last:
                return ((unit[:, 1:].float() + delta.float()) * self.final.float()).to(BF)
            x = torch.cat([x[:, :1], (x[:, 1:].float() + rms[:, 1:] * delta.float()).to(BF)], dim=1)
        raise ValueError("Missing draft layers")

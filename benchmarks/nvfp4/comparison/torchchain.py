"""A library-only DSpark chain with torch.compile, FlashInfer packing and CUDA graph replay."""

import argparse
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor
from torch._dynamo.utils import counters

from benchmarks.nvfp4.comparison import rival

BF = torch.bfloat16
SPAN = 1152 + 16
VOCAB = 151936
FEATURES = (1, 9, 17, 25, 33)
D = 15
FP8 = torch.float8_e4m3fn
FP4 = torch.float4_e2m1fn_x2


# Treat the vendor packing function and scaled GEMM as one opaque Inductor
# call. No custom device code; everything else in the body is traceable.
@torch.library.custom_op("chaincontrol::project", mutates_args=())
def packed(
    x: Tensor, w: Tensor, scale: Tensor, weight_scale: Tensor, activation: Tensor, inv: Tensor
) -> Tensor:
    from flashinfer import nvfp4_quantize

    if x.shape[0] % 16:
        x0 = F.pad(x, (0, 0, 0, (-x.shape[0]) % 16))
    else:
        x0 = x.contiguous()
    a, s = nvfp4_quantize(x0, inv)
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    y = F.scaled_mm(
        a.view(FP4),
        w.view(FP4).T,
        [s.flatten().view(FP8), activation],
        recipe,
        [scale, weight_scale],
        recipe,
        swizzle_a=layout,
        swizzle_b=layout,
        output_dtype=BF,
    )
    return y[: len(x)]


@packed.register_fake
def fake(x, w, scale, weight_scale, activation, inv):
    return x.new_empty((x.shape[0], w.shape[0]))


def fp8(w):
    scale = w.abs().amax().float() / 448
    out = torch.empty_like(w, dtype=FP8, device="cuda")
    for k in range(0, len(w), 4096):
        out[k : k + 4096].copy_(w[k : k + 4096].float() / scale)
    return out, scale.to("cuda"), torch.ones((), device="cuda")


def project(x, w):
    if len(w) == 5:
        return packed(x, *w)
    if len(w) == 1:
        return F.linear(x, w[0])
    weight, scale, one = w
    # Compute each scale from this row alone; later guesses must not affect it.
    a = x.float()
    v = a.abs().amax(-1, keepdim=True).clamp_min(1.0e-8) / 448.0
    recipe = F.ScalingType.TensorWise
    y = F.scaled_mm(
        (a / v).to(FP8),
        weight.T,
        one,
        recipe,
        scale,
        recipe,
        output_dtype=torch.float32,
        use_fast_accum=True,
    )
    return (y * v).to(BF)


def pack(state, i, draft):
    prefix = ("" if draft else "model.") + f"layers.{i}."

    def read(name):
        return state[prefix + name].cuda()

    def mat(*names):
        w = torch.cat([read(n + ".weight") for n in names], 0)
        if draft:
            return fp8(w)

        def shared(key):
            vals = [state[prefix + n + "." + key].item() for n in names]
            if len(set(vals)) != 1 or not vals[0] > 0:
                raise ValueError("Unexpected global scale")
            return torch.tensor(vals[0], device="cuda")

        scale = torch.cat([read(n + ".weight_scale").view(torch.uint8) for n in names], 0)
        s = (
            scale.view(-1, 4, 32, scale.size(1) // 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .flatten()
            .view(FP8)
        )
        v = shared("input_scale")
        return w, s, shared("weight_scale_2"), v, 1 / v

    return (
        read("input_layernorm.weight"),
        read("post_attention_layernorm.weight"),
        read("self_attn.q_norm.weight"),
        read("self_attn.k_norm.weight"),
        mat("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        mat("self_attn.o_proj"),
        mat("mlp.gate_proj", "mlp.up_proj"),
        mat("mlp.down_proj"),
    )


def norm(x, w):
    return F.rms_norm(x, (w.shape[-1],), w, eps=1.0e-6)


def rotate(x, rot):
    a, b = x.chunk(2, -1)
    return x * rot[0] + torch.cat((-b, a), -1) * rot[1]


def layer(x, weights, rot, pos, keys, vals, qstarts, kstarts, causal, prompt):
    n1, n2, nq, nk, wq, wo, wg, wd = weights
    z = project(norm(x, n1), wq)
    q, k, v = z.view(len(x), 48, 128).split((32, 8, 8), dim=1)
    q = rotate(norm(q.contiguous(), nq), rot)
    k = rotate(norm(k.contiguous(), nk), rot)
    if prompt:
        keys[: len(x)].copy_(k)
        vals[: len(x)].copy_(v)
        y = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            is_causal=True,
            enable_gqa=True,
        )[0].transpose(0, 1)
    else:
        keys.index_copy_(0, pos, k)
        vals.index_copy_(0, pos, v)
        y = torch.ops.aten._flash_attention_forward(
            q, keys, vals, qstarts, kstarts, len(x), keys.shape[0], 0.0, causal, False
        )[0]
    x = x + project(y.reshape(len(x), 4096).contiguous(), wo)
    gate, up = project(norm(x, n2), wg).chunk(2, dim=1)
    return x + project(F.silu(gate) * up, wd)


def transition(root, scores, weights, topk):
    # Every possible predecessor can compute its greedily conditioned successor in parallel.
    left, right = weights
    values, ids = torch.topk(scores, topk, dim=1, sorted=False)
    prev = torch.cat((root.expand(1, topk), ids[:-1]))
    a = left.index_select(0, prev.flatten()).view(D, topk, -1)
    b = right.index_select(0, ids.flatten()).view(D, topk, -1)
    winners = (torch.bmm(a, b.transpose(1, 2)).float() + values[:, None, :].float()).argmax(-1)
    j = torch.zeros(1, dtype=torch.long, device=root.device)
    chain = []
    for row in winners.unbind():
        j = row.gather(0, j)
        chain.append(j)
    return ids.gather(1, torch.stack(chain)).view(-1)


def load(path):
    state = {}
    for file in sorted((path / "nv_kv16").glob("model*.safetensors")):
        state.update(load_file(file, device="cpu"))
    return state, load_file(path / "flat_dspark/model.safetensors", device="cpu")


class Runner:
    def __init__(self, args):
        state, draft = load(args.path)
        self.embedding = state["model.embed_tokens.weight"].cuda()
        self.norm = state["model.norm.weight"].cuda()
        self.head = (
            (state["lm_head.weight"].cuda(),)
            if args.head == "bf16"
            else fp8(state["lm_head.weight"].cuda())
        )
        self.target = [pack(state, i, False) for i in range(36)]
        self.draft = [pack(draft, i, True) for i in range(5)]
        self.dhead = fp8(draft["lm_head.weight"].cuda())
        self.embed = draft["embed_tokens.weight"].cuda()
        self.end = draft["norm.weight"].cuda()
        self.fc = draft["fc.weight"].cuda()
        self.hn = draft["hidden_norm.weight"].cuda()
        self.kv = torch.cat(
            [draft[f"layers.{i}.self_attn.{k}_proj.weight"] for i in range(5) for k in ("k", "v")]
        ).cuda()
        self.knorm = torch.stack([w[3] for w in self.draft])[:, None, None, :]
        self.weights = tuple(draft[f"markov_head.markov_w{i}.weight"].cuda() for i in (1, 2))
        self.cache = torch.empty((41, 2, SPAN, 8, 128), device="cuda", dtype=BF)
        self.pos = torch.arange(16, device="cuda")
        self.q = [torch.tensor([0, x], device="cuda", dtype=torch.int32) for x in (D, 16)]
        self.starts = [x.clone() for x in self.q]
        self.root = torch.full((1,), 0, dtype=torch.long, device="cuda")
        self.mask = torch.full((D - 1,), 151669, dtype=torch.long, device="cuda")
        self.topk = args.topk
        phase = torch.outer(
            torch.arange(SPAN, device="cuda", dtype=torch.float32),
            1.0
            / (1000000.0 ** (torch.arange(0, 128, 2, device="cuda", dtype=torch.float32) / 128)),
        )
        phase = phase.repeat(1, 2)[:, None]
        self.rot = phase.cos().to(BF), phase.sin().to(BF)
        self.core = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        self.prompt = (
            torch.compile(layer, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False})
            if args.prompt
            else layer
        )
        self.step = torch.compile(
            transition, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

    def features(self, states, pos, rot):
        z = F.linear(torch.cat(states, -1), self.fc)
        h = F.linear(norm(z, self.hn), self.kv)
        k, v = h.view(len(pos), 5, 2, 8, 128).permute(1, 2, 0, 3, 4).unbind(1)
        k = rotate(F.rms_norm(k.contiguous(), (128,), None, eps=1.0e-6) * self.knorm, rot)
        self.cache[36:, 0].index_copy_(1, pos, k)
        self.cache[36:, 1].index_copy_(1, pos, v)

    def score(self, seq, pos, rot, initial):
        x = F.embedding(seq, self.embedding)
        states = []
        fn = self.prompt if initial else self.core
        for i, w in enumerate(self.target):
            x = fn(x, w, rot, pos, *self.cache[i], self.q[1], self.starts[1], True, initial)
            if i in FEATURES:
                states.append(x)
        z = norm(x[-1:] if initial else x, self.norm)
        ids = project(z, self.head).argmax(-1)
        self.features(states, pos, rot)
        return ids

    def prefill(self, prompt):
        n = len(prompt)
        positions = torch.arange(n, device="cuda")
        self.pos.copy_(positions[-1] + 1 + torch.arange(16, device="cuda"))
        self.starts[0][1] = n + D
        self.starts[1][1] = n + 16
        ids = self.score(
            torch.tensor(prompt, device="cuda"), positions, [t[:n] for t in self.rot], True
        )
        self.root.copy_(ids)
        return ids.item()

    def draft_tokens(self, rot):
        x = F.embedding(torch.cat((self.root, self.mask)), self.embed)
        for i, w in enumerate(self.draft):
            x = self.core(
                x,
                w,
                rot,
                self.pos[:D],
                *self.cache[i + 36],
                self.q[0],
                self.starts[0],
                False,
                False,
            )
        scores = project(norm(x, self.end), self.dhead)
        return self.step(self.root, scores, self.weights, self.topk)

    def verify(self, seq, rot):
        return self.score(seq, self.pos, rot, False)

    def decode(self):
        rot = [r.index_select(0, self.pos) for r in self.rot]
        guesses = self.draft_tokens([a[:D] for a in rot])
        ids = self.verify(torch.cat((self.root, guesses)), rot)
        count = (guesses == ids[:D]).int().cumprod(0).sum().view(1)
        self.root.copy_(ids.gather(0, count))
        n = count + 1
        self.pos.add_(n)
        for t in self.starts:
            t[1:].add_(n)
        self.result = torch.cat((n, ids))

    def capture(self):
        for n in (117, 211, 1024):
            self.prefill(rival.REQUEST["ids"][:n])
            self.decode()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.decode()

    def generate(self, prompt, limit):
        if not prompt or limit < 1 or len(prompt) + limit > 1152:
            raise ValueError("Context overflow")
        output = [self.prefill(prompt)]
        passes = []
        while len(output) < limit and output[-1] not in rival.STOP:
            self.graph.replay()
            count, *ids = self.result.tolist()
            for j in range(count):
                output.append(ids[j])
                if output[-1] in rival.STOP or len(output) == limit:
                    break
            passes.append(j + 1)
        return output, {"passes": passes}

    def replay(self, prompt, output):
        # A second, contiguous causal run with no predictions.
        generated = [self.prefill(prompt)]
        for i in range(0, len(output) - 1, 16):
            m = min(16, len(output) - 1 - i)
            seq = torch.tensor(output[i : i + m] + [0] * (16 - m), device="cuda")
            rot = [r.index_select(0, self.pos) for r in self.rot]
            generated.extend(self.verify(seq, rot).tolist()[:m])
            self.pos.add_(m)
            self.starts[1][1:].add_(m)
        if generated != output:
            raise ValueError("Contiguous verifier mismatch")


@torch.inference_mode()
def run(args):
    torch.manual_seed(5090)
    torch._dynamo.config.recompile_limit = 20
    if len(set(args.groups)) != len(args.groups):
        raise ValueError("Repeated groups")
    r = Runner(args)
    print("loaded", torch.cuda.memory_allocated() // 1000000, "MB", flush=True)
    r.capture()
    print("compiled", counters["stats"], flush=True)
    data = json.loads((args.path / "data.json").read_bytes())
    for group in ("pilot_instructions", "pilot_math"):
        for item in data[group][:2]:
            seq, details = r.generate(item["prompt"], 128)
            assert len(seq) > 2 and all(0 <= i < VOCAB for i in seq)
            print(group, "passes", len(details["passes"]), "tokens", len(seq))
            r.replay(item["prompt"], seq)
    if args.prompt:
        lengths = sorted({len(item["prompt"]) for g in args.groups for item in data[g]})
        for n in lengths:
            r.prefill(rival.REQUEST["ids"][:n])
    settings = {
        "source": "nvidia/Qwen3-8B-NVFP4",
        "checkpoint_revision": rival.NVREV,
        "draft_revision": rival.DSREV,
        "input_tokenizer_revision": rival.REQUEST["revision"],
        "draft": "fp8",
        "head": args.head,
        "topk": args.topk,
        "compiled": "target and draft layers, Markov transition",
        "prompt_compiled": args.prompt,
        "cuda_graph": True,
    }
    name = f"torch_chain_{args.head}_{args.topk}" + ("_prefill" if args.prompt else "")
    env = {
        "packages": {k: version(k) for k in ["torch", "flashinfer-python", "triton", "safetensors"]}
    }
    start = counters["stats"]["unique_graphs"]
    # Never admit timings containing compilation into the comparison.
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        staged = argparse.Namespace(**{**vars(args), "out": Path(tmp)})
        rival.record(staged, name, r.generate, settings, env)
        print("compiled", counters["stats"], flush=True)
        if counters["stats"]["unique_graphs"] != start:
            raise ValueError("Unexpected recompile during measurement")
        for path in staged.out.glob("*.results.json"):
            (args.out / path.name).hardlink_to(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--path", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", default=["pilot_instructions", "pilot_math"])
    cli.add_argument("--head", choices=["bf16", "fp8"], default="bf16")
    cli.add_argument("--topk", choices=[64, 128, 256, 512, 1024], type=int, default=256)
    cli.add_argument("--prompt", action="store_true")
    opts = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(opts)

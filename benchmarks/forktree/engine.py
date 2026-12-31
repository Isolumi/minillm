"""Experimental batch-one DFlash verifier. Does not replace minillm.runner.Runner."""

import heapq
import json
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from minillm.attention import angles, rotate, sdpa
from minillm.layers import norm
from minillm.model import load_checkpoint
from minillm.runner import Runner

from . import kernels as K
from .native import CONTEXT, VOCAB, WIDTH, Products, Search, library

HERE = Path(__file__).resolve().parent
REQUEST = json.loads((HERE.parent / "baseline/request.json").read_text())
SPAN = CONTEXT + WIDTH
BF = torch.bfloat16
FP = torch.float16


def prior_tree(root, rows):
    """Original top-32 marginal search. Each depth shares one ranking across parents."""
    heap = [(0.0, -1, root, 0, 0)]
    children = {}
    depths, ids, masks, costs = [], [], [], []
    while len(ids) < WIDTH:
        cost, parent, token, depth, rank = heapq.heappop(heap)
        slot = len(ids)
        ids.append(token)
        depths.append(depth)
        masks.append((masks[parent] if parent >= 0 else 0) | (1 << slot))
        costs.append(cost)
        children[parent, token] = slot
        if parent >= 0 and rank + 1 < len(rows[depth - 1]):
            value, token = rows[depth - 1][rank + 1]
            heapq.heappush(heap, (costs[parent] - value, parent, int(token), depth, rank + 1))
        if depth < len(rows):
            value, token = rows[depth][0]
            heapq.heappush(heap, (cost - value, slot, int(token), depth + 1, 0))
    return [ids, depths, masks], children


def prompt_index(tokens, *, packed=False):
    """Use one contiguous token buffer or the reference eight-gram dictionary."""
    if packed:
        return array("I", tokens).tobytes()
    result = defaultdict(list)
    for j in range(8, len(tokens)):
        result[tuple(tokens[j - 8 : j])].append(j)
    return result


def _packed_ends(data, suffix):
    # The last match must leave at least one token to copy. A byte match
    # can straddle two IDs. Advance to the next token boundary even after
    # a valid hit so repeated/overlapping matches keep their original order.
    key = array("I", suffix)
    width = key.itemsize
    start = 0
    while (pos := data.find(key, start, len(data) - width)) >= 0:
        index, offset = divmod(pos, width)
        if not offset:
            yield index + len(suffix)
        start = (index + 1) * width


def lookup(table, prompt, reply):
    """Keep the control's request-only shortcut for long verbatim copies."""
    if len(reply) < 8:
        return []
    best = (0, 0)
    guesses = []
    suffix = reply[-8:]
    ends = _packed_ends(table, suffix) if isinstance(table, bytes) else table.get(tuple(suffix), ())
    for end in ends:
        size = 8
        while size < min(len(reply), end) and reply[-size - 1] == prompt[end - size - 1]:
            size += 1
        n = min(WIDTH - 1, len(prompt) - end)
        if (size, n) > best:
            best = (size, n)
            guesses = prompt[end : end + n]
    return guesses


@dataclass
class Linear:
    weight: torch.Tensor
    scale: torch.Tensor
    activation: torch.Tensor | None

    @classmethod
    def pack(cls, w, activation=None):
        scale = w.abs().amax().float().clamp_min(1.0e-8) / 448
        fp8 = torch.float8_e4m3fn
        out = torch.empty_like(w, dtype=fp8)
        for i in range(0, w.shape[0], 4096):
            out[i : i + 4096].copy_(w[i : i + 4096].float() / scale)
        return cls(out, scale, activation)

    def prefill(self, x, one):
        # Quantize each prompt position separately before restoring its own scale.
        q, s = K.per_row(x.view(-1, x.shape[-1]))
        y = torch._scaled_mm(
            q, self.weight.t(), one, self.scale, out_dtype=torch.float32, use_fast_accum=True
        )
        return (y * s).half()[None]

    def draft(self, x):
        q, s = K.quant(x.view(-1, x.shape[-1]))
        return torch._scaled_mm(
            q, self.weight.t(), s, self.scale, out_dtype=BF, use_fast_accum=True
        )[None]

    def project(self, q, products):
        return products.target(q, self.weight, self.activation, self.scale)


@dataclass
class Cache:
    keys: torch.Tensor
    values: torch.Tensor


@dataclass
class Layer:
    before: torch.Tensor
    after: torch.Tensor
    norms: dict
    qkv: Linear
    out: Linear
    gate_up: Linear
    down: Linear
    cache: Cache

    @classmethod
    def pack(cls, w, storage, scales=(None,) * 4):
        att = {
            key.removeprefix("self_attn."): v
            for key, v in w.items()
            if key.startswith("self_attn.")
        }
        qkv = torch.cat([att[x + "_proj.weight"] for x in "qkv"])
        gate = torch.cat([w["mlp.gate_proj.weight"], w["mlp.up_proj.weight"]])
        weights = (qkv, att["o_proj.weight"], gate, w["mlp.down_proj.weight"])
        matrices = [Linear.pack(t, s) for t, s in zip(weights, scales, strict=True)]
        cache = Cache(
            *storage.view(w["input_layernorm.weight"].dtype)
            .view(2, storage.shape[1], 8, 128)
            .unbind()
        )
        return cls(
            w["input_layernorm.weight"],
            w["post_attention_layernorm.weight"],
            {k: att[k] for k in ("q_norm.weight", "k_norm.weight")},
            *matrices,
            cache,
        )


class Prototype:
    """One resident target and drafter. Change search policy outside graph capture."""

    packed_prompt = False
    # Only serial comparisons opt in to sharing capture resources. Keep
    # draft scratch separate from verification, which consumes its output.
    capture_stream = None
    draft_pool = None
    target_pool = None
    # Optional (committed prefix length, verifier graph) for longer replies.
    # Both captures must share the same token, position, search and KV buffers.
    target_transition = None

    def __init__(self, path, model, *, capacity=CONTEXT):
        if type(capacity) is not int or not CONTEXT <= capacity <= 32768 - WIDTH:
            raise ValueError("The Qwen context must leave room for all speculative rows")
        span = capacity + WIDTH
        self.path = Path(path)
        self.model = Path(model)
        lib = library(self.path / "forktree.so")
        self.products = Products(lib)
        self.search = None
        # A common backing store lets all 36 target and 5 draft caches advance together.
        self.cache = torch.empty((82, span, 1024), device="cuda", dtype=torch.int16)
        self._load_target()
        torch.cuda.empty_cache()
        self.dhead = Linear.pack(self.head.to(BF), torch.tensor(0.5, device="cuda"))
        self.draft_head = None  # Optional smaller projection for proposals only.
        self._load_draft()
        self.pos = torch.arange(WIDTH, device="cuda")
        self.lengths = torch.tensor([0, WIDTH], device="cuda", dtype=torch.int32)
        self.tree = torch.zeros((3, WIDTH), device="cuda", dtype=torch.long)
        self.rot = {t: angles(torch.arange(span, device="cuda"), t) for t in (BF, FP)}
        torch.cuda.empty_cache()

    def _load_target(self):
        ref = Runner.from_checkpoint(load_checkpoint(self.model), capacity=SPAN, rmsnorm="triton")
        self.eos = tuple(sorted(ref.eos_ids))
        if self.eos != (151643, 151645):
            raise ValueError("Expected Qwen3-8B stop tokens")
        m = ref.model
        self.embedding, self.norm, self.head = m.embedding, m.final_norm, m.head
        self.normalize = m.normalize
        # Frozen per-layer scales from the original 1,024-input calibration.
        scales = torch.tensor(json.loads((HERE / "scales.json").read_text()), device="cuda")
        self.layers = [
            Layer.pack(w, self.cache[2 * i : 2 * i + 2], scales[i])
            for i, (w, _) in enumerate(m.layers)
        ]

    def _load_draft(self):
        draft = self.path / "dflash"
        cfg = json.loads((draft / "config.json").read_text())
        self.features = cfg["dflash_config"]["target_layer_ids"]
        self.mask = cfg["dflash_config"]["mask_token_id"]
        if self.features != [1, 9, 17, 25, 33] or cfg["block_size"] != 16:
            raise ValueError("Expected Qwen3-8B-DFlash-b16")
        self.install_backbone(load_file(draft / "model.safetensors", device="cpu"), 16)

    def install_backbone(self, state, size):
        """Install five draft layers before capture. The target and its head stay resident."""
        if size not in (15, 16):
            raise ValueError("Expected 15 proposals with or without a separate anchor row")
        self.query = torch.tensor([0, size], device="cuda", dtype=torch.int32)
        self.extra = torch.tensor([0, WIDTH - size], device="cuda", dtype=torch.int32)
        self.buf = torch.full((1, size), self.mask, device="cuda", dtype=torch.long)
        self.fc, self.hidden_norm, self.final_norm = [
            state[k].to("cuda", BF) for k in ("fc.weight", "hidden_norm.weight", "norm.weight")
        ]
        self.dlayers = []
        kv = []
        for i in range(5):
            prefix = f"layers.{i}."
            w = {
                k[len(prefix) :]: v.to("cuda", BF) for k, v in state.items() if k.startswith(prefix)
            }
            kv.extend([w["self_attn.k_proj.weight"], w["self_attn.v_proj.weight"]])
            self.dlayers.append(Layer.pack(w, self.cache[72 + 2 * i : 74 + 2 * i]))
        self.kv = torch.cat(kv)
        self.knorm = torch.stack([layer.norms["k_norm.weight"] for layer in self.dlayers])
        self.cross = Linear.pack(self.fc), Linear.pack(self.kv)

    def _features(self, hidden, pos, rot, *, prefill=False):
        x = torch.cat(hidden, -1).to(BF)
        use_fp8 = self.fast_context and not prefill
        x = self.cross[0].draft(x) if use_fp8 else F.linear(x, self.fc)
        x = K.draft_norm(x, self.hidden_norm)
        context = self.cross[1].draft(x) if use_fp8 else F.linear(x, self.kv)
        if not prefill:
            K.write_pair(context, self.knorm, rot, pos, self.cache[-10:].view(BF))
            return
        pairs = context.view(1, -1, 5, 2, 8, 128)
        for i, layer in enumerate(self.dlayers):
            key = rotate(norm(pairs[:, :, i, 0].contiguous(), self.knorm[i]), rot)
            layer.cache.keys.index_copy_(0, pos, key[0])
            layer.cache.values.index_copy_(0, pos, pairs[0, :, i, 1])

    def prefill(self, prompt):
        n = len(prompt)
        x = F.embedding(torch.tensor([prompt], device="cuda"), self.embedding)
        pos = torch.arange(n, device="cuda")
        rot = [t[:, :n] for t in self.rot[FP]]
        hidden = []
        one = self.products.one
        for i, l in enumerate(self.layers):
            a = self.normalize(x, l.before)
            q = K.qkv(l.qkv.prefill(a, one), l.norms, rot, pos, l.cache)
            y = sdpa(q, l.cache.keys[None, :n], l.cache.values[None, :n], causal=n > 1)
            x = x + l.out.prefill(y.flatten(2).contiguous(), one)
            gate, up = l.gate_up.prefill(self.normalize(x, l.after), one).chunk(2, dim=2)
            x = x + l.down.prefill(F.silu(gate) * up, one)
            if i in self.features:
                hidden.append(x)
        first = F.linear(self.normalize(x[:, -1], self.norm), self.head)[0].argmax().item()
        self._features(hidden, pos, [a[:, :n] for a in self.rot[BF]], prefill=True)
        self.pos.copy_(torch.arange(n, n + WIDTH, device="cuda"))
        self.lengths[1:].fill_(n + WIDTH)
        self.buf.fill_(self.mask)
        self.buf[0, :1].fill_(first)
        return first

    def _draft(self):
        size = self.buf.shape[1]
        pos = self.pos[:size]
        rot = [t.index_select(1, pos) for t in self.rot[BF]]
        length = self.lengths - self.extra
        x = F.embedding(self.buf, self.embedding).to(BF)
        for l in self.dlayers:
            q = K.qkv(l.qkv.draft(K.draft_norm(x, l.before)), l.norms, rot, pos, l.cache)
            y = torch.ops.aten._flash_attention_forward(
                q[0],
                l.cache.keys,
                l.cache.values,
                self.query,
                length,
                size,
                self.cache.size(1),
                0.0,
                False,
                False,
            )[0]
            x = x + l.out.draft(y.view(1, size, -1))
            gate, up = l.gate_up.draft(K.draft_norm(x, l.after)).chunk(2, dim=2)
            x = x + l.down.draft(F.silu(gate) * up)
        head = self.draft_head if self.draft_head is not None else self.dhead
        logits = head.draft(K.draft_norm(x, self.final_norm))[0]
        # DFlash skips the anchor's logits. DSpark predicts from the anchor itself.
        if self.device_search:
            self.search.plan(self.buf, logits[-15:], self.tree)
        else:
            values, ids = logits.topk(WIDTH)
            self.ranked = torch.stack([values[-15:].float().log_softmax(-1), ids[-15:].float()], -1)

    def _verify_scores(self, last):
        """Choose on tree rows. Prompt scoring has a separate first-token path."""
        approx = self.dhead.project(K.fixed(last, self.dhead.activation), self.products)[0]
        return K.choose(last, approx, self.head)

    def _verify(self):
        # Rotary positions use logical depth, KV writes go into distinct physical rows.
        positions = self.pos[:1] + self.tree[1]
        rot = [a.index_select(1, positions) for a in self.rot[FP]]
        paths = K.paths(self.tree) if self.ordered else None
        x = F.embedding(self.tree[0:1], self.embedding)
        hidden = []
        for i, l in enumerate(self.layers):
            a, x = K.normalized(x, l.before, l.qkv.activation)
            q = K.qkv(l.qkv.project(a, self.products), l.norms, rot, self.pos, l.cache)
            if self.ordered:
                q8 = K.ordered(
                    q, l.cache.keys, l.cache.values, self.pos, self.tree, paths, l.out.activation
                )
            else:
                y = K.attention(q, l.cache.keys, l.cache.values, self.tree[2], self.pos, WIDTH)
                q8 = K.fixed(y.view(WIDTH, -1), l.out.activation)
            att = l.out.project(q8, self.products)
            a, x = K.normalized(x, l.after, l.gate_up.activation, att)
            h = l.gate_up.project(a, self.products)
            x = x + l.down.project(K.gate(h, l.down.activation), self.products)
            if i in self.features:
                hidden.append(x)
        last = self.normalize(x, self.norm)[0]
        self.choices = self._verify_scores(last)
        self._features(hidden, self.pos, [a.index_select(1, positions) for a in self.rot[BF]])
        if self.device_search:
            self.search.commit(
                self.tree, self.choices, self.pos, self.lengths, self.buf, self.cache, self.eos
            )

    def _host_plan(self, root):
        tree, children = prior_tree(root, self.ranked.tolist())
        self.tree.copy_(torch.tensor(tree, device="cuda", dtype=torch.long))
        return children

    def _copy_plan(self, root, guesses):
        n = len(guesses)
        tree = [
            [root] + guesses + [self.mask] * (WIDTH - 1 - n),
            list(range(WIDTH)),
            [(1 << (i + 1)) - 1 for i in range(WIDTH)],
        ]
        self.tree.copy_(torch.tensor(tree, device="cuda", dtype=torch.long))
        if self.device_search:
            self.search.linear(n)

    def _host_commit(self, output, limit, guesses, children):
        choices = self.choices.tolist()
        slots = []
        node = 0
        while node is not None and len(output) < limit and output[-1] not in self.eos:
            slots.append(node)
            tok = choices[node]
            output.append(tok)
            if guesses:
                node = node + 1 if node < len(guesses) and tok == guesses[node] else None
            else:
                node = children.get((node, tok))
        n = len(slots)
        if slots[-1] + 1 != n:
            src = torch.tensor(slots, device="cuda") + self.pos[:1]
            kept = self.cache.index_select(1, src)
            self.cache.index_copy_(1, self.pos[:n], kept)
        self.pos.add_(n)
        self.lengths[1:].add_(n)
        self.buf[0, :1].fill_(output[-1])
        return n

    def share_capture_workspace(self):
        """Call before copying variants that share one cache and run serially."""
        self.capture_stream = torch.cuda.Stream()
        self.draft_pool = torch.cuda.graph_pool_handle()
        self.target_pool = torch.cuda.graph_pool_handle()

    def capture(self, *, ordered, tables=None, fast_context=False, search=None, **scoring):
        self.device_search = tables is not None or search is not None
        self.ordered = ordered
        self.fast_context = fast_context
        if search is not None:
            if tables is not None or scoring:
                raise ValueError("An explicit search already owns its scoring parameters")
            self.search = search
        elif self.device_search:
            self.search = Search(self.products.lib, tables, **scoring)
        elif scoring:
            raise ValueError("Branch scoring requires the count tables")
        stream = self.capture_stream if self.capture_stream is not None else torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                prompt = REQUEST["ids"]
                root = self.prefill(prompt)
                if self.device_search:
                    self.search.reset(prompt, root, 128)
                self._draft()
                if not self.device_search:
                    self._host_plan(root)
                self._verify()
        torch.cuda.current_stream().wait_stream(stream)
        self.draft_graph = torch.cuda.CUDAGraph()
        self.target_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.draft_graph, pool=self.draft_pool, stream=stream):
            self._draft()
        with torch.cuda.graph(self.target_graph, pool=self.target_pool, stream=stream):
            self._verify()
        torch.cuda.synchronize()

    def generate(self, prompt, limit):
        capacity = self.cache.size(1) - WIDTH
        if not prompt or limit < 1 or len(prompt) + limit > capacity:
            raise ValueError(f"A nonempty prompt and reply must fit in {capacity:,} tokens")
        if any(not 0 <= token < VOCAB for token in prompt):
            raise ValueError("Invalid token ID")
        start = time.perf_counter()
        output = [self.prefill(prompt)]
        torch.cuda.synchronize()
        first = time.perf_counter()
        if self.device_search:
            self.search.reset(prompt, output[0], limit)
        lengths, copies = [], []
        table = prompt_index(prompt, packed=self.packed_prompt and len(prompt) >= 512)
        target = self.target_graph
        transition = self.target_transition
        while len(output) < limit and output[-1] not in self.eos:
            guesses = lookup(table, prompt, output)
            children = None
            if guesses:
                self._copy_plan(output[-1], guesses)
            else:
                self.draft_graph.replay()
                if not self.device_search:
                    children = self._host_plan(output[-1])
            # The last emitted token enters the cache in this pass.
            if transition is not None and len(prompt) + len(output) - 1 >= transition[0]:
                target = transition[1]
                transition = None
            target.replay()
            if self.device_search:
                result = self.search.result.tolist()
                n = result[0]
                assert 1 <= n <= min(WIDTH, limit - len(output))
                output.extend(result[1 : n + 1])
            else:
                n = self._host_commit(output, limit, guesses, children)
            lengths.append(n)
            copies.append(bool(guesses))
        torch.cuda.synchronize()
        return output, {
            "ttft_ms": (first - start) * 1000,
            "block_lengths": lengths,
            "lookup_rounds": copies,
        }

    def close(self):
        torch.cuda.synchronize()
        self.products.close()

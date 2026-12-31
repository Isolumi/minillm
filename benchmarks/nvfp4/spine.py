"""DSpine proposals for the same 32-slot Qwen verifier.

The b16 checkpoint has causal draft attention. We extrapolate it to one
anchor plus 31 future positions. Only verified tokens enter the prefix.
"""

import copy
import ctypes as C
import hashlib
import json
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load_file

from benchmarks.forktree import kernels as K
from benchmarks.forktree.engine import BF, FP
from benchmarks.forktree.native import WIDTH, Search, check, pointers
from benchmarks.forktree.prepare import verify
from benchmarks.pctree.parallel import COMPACT

from . import first
from .attention import draft
from .engine import Block
from .matrix import Matrix, _require

MODEL = "tencent/Qwen3-8B-DSpine-b16"
REVISION = "bdf1fb7373e72ef19139f66b4b259b9cac49bee6"
HASHES = {
    "config.json": "77b77b060cdacd740e1b719c1154cf3dc5a719d070a0fd13c58469c623254286",
    "model.safetensors": "76414e36946fc8bf4b7875c1b0152b3a360830c9c4286872348cdd912623fd0f",
}
DEPTH = 31
BUCKETS = 64
POOLS = 8
SHORTLIST = BUCKETS * 2
RANK = 1536


@triton.jit
def _unit(x, y, rms, residual=None, low=None):
    r = tl.program_id(0)
    ix = r * 4096 + tl.arange(0, 4096)
    v = tl.load(x + ix).to(tl.float32)
    if residual is not None:
        # Round both the projection and the sum to BF16. The bridge
        # needs the updated residual as well as the normalized vector.
        delta = tl.load(residual + ix).to(tl.float32).to(tl.bfloat16)
        v = (v + delta.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(x + ix, v)
    # A subnormal Python literal (e.g. 1e-38) promotes this entire
    # calculation to FP64 in Triton. Keep the lower bound normal in FP32.
    scale = tl.sqrt(tl.maximum(tl.sum(v * v, 0) / 4096.0, 1.2e-38))
    z = v / (scale + 1.0e-6)
    if y is not None:
        tl.store(y + ix, z)
    if low is not None:
        # RMS normalization bounds every element by sqrt(4096) = 64.
        tl.store(low + ix, (z * 4.0).to(tl.float8e4nv))
    tl.store(rms + r, scale)


@triton.jit
def _code(y, book, root, packed=None):
    r = tl.program_id(0)
    i = tl.arange(0, 1024)
    if r == 0:
        idx = tl.load(root).to(tl.int32)
        z = tl.load(book + idx * 1024 + i).to(tl.float32) * 32.0
    else:
        v = tl.load(y + r * 1024 + i).to(tl.float32)
        z = v * 32.0 / (tl.sqrt(tl.sum(v * v, 0)) + 1.0e-6)
    if packed is None:
        tl.store(y + r * 1024 + i, z)
    else:
        # Each code has norm 32. Keep BF16 rounding before the power-of-two scale.
        scaled = z.to(tl.bfloat16).to(tl.float32) * 8.0
        tl.store(packed + r * 1024 + i, scaled.to(tl.float8e4nv))


@triton.jit
def _message(a, b, m, qry, low: tl.constexpr = False):
    # A learned gate controls the message from the preceding position.
    r = tl.program_id(0)
    d = tl.arange(0, 512)
    if r == 0:
        tl.store(m + d, tl.full((512,), 0.0, tl.float32))
    else:
        q = tl.load(a + r * 1536 + d).to(tl.float32) + tl.load(b + d).to(tl.float32)
        k = tl.load(a + r * 1536 - 1024 + d).to(tl.float32)
        v = tl.load(a + r * 1536 - 512 + d).to(tl.float32)
        out = tl.sigmoid(q + k) * v
        if low:
            out = tl.minimum(448.0, tl.maximum(-448.0, out)).to(tl.float8e4nv)
        tl.store(m + r * 512 + d, out)
        if qry is not None:
            tl.store(qry + (r - 1) * 512 + d, q)


@triton.jit
def _inject(x, rms, delta):
    p = tl.program_id(0)
    i = p * 512 + tl.arange(0, 512)
    z = tl.load(x + i).to(tl.float32) + tl.load(rms + p // 8) * tl.load(delta + i).to(tl.float32)
    tl.store(x + i, z)


@triton.jit
def _edges(root, ids, send, gains, qry, mout, gout, N: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, 512)
    sender = tl.load(root) if r < N else tl.load(ids + r - N)
    tok = tl.load(ids + r).to(tl.int32)
    i = sender.to(tl.int32) * 1024 + d
    z = tl.load(send + i).to(tl.float32)
    v = tl.load(send + i + 512).to(tl.float32)
    q = tl.load(qry + r // N * 512 + d)
    x = (tl.sigmoid(q + z) * v).to(tl.bfloat16)
    tl.store(mout + r * 512 + d, x)
    tl.store(gout + r * 512 + d, tl.load(gains + tok * 512 + d))


@triton.jit
def _base_score(
    raw,
    gain,
    head,
    ids,
    out,
    N: tl.constexpr,
    STOP_A: tl.constexpr,
    STOP_B: tl.constexpr,
):
    r = tl.program_id(0)
    d = tl.arange(0, 4096)
    token = tl.load(ids + r).to(tl.int32)
    u = tl.load(raw + r // N * 4096 + d).to(tl.float32) * tl.load(gain + d).to(tl.float32)
    w = tl.load(head + token * 4096 + d).to(tl.float32)
    score = tl.sum(u * w, 0)
    if STOP_A >= 0:
        # A terminal ID can end a pass at its parent. It never needs a
        # child slot. Exclude it before the planner normalizes each row.
        score = tl.where((token == STOP_A) | (token == STOP_B), -float("inf"), score)
    tl.store(out + r, score)


@triton.jit
def _proposal_ids(X, Map, Ids, Scores, G: tl.constexpr, PER: tl.constexpr, T: tl.constexpr):
    # Select the two largest scores per vocabulary bucket.
    group = tl.program_id(0)
    j = tl.arange(0, T)
    N = 98304 // G
    beg = group * N
    raw = tl.load(X + beg + j, j < N, 0.0)
    bits = raw.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    bits = tl.where(bits == 32768, 0, bits)
    mag = tl.where(bits >= 32768, bits ^ 65535, bits + 32768)
    v = tl.where(j < N, (mag << 13) + (8191 - j), 0)
    for i in tl.static_range(PER):
        rank = 8191 - (tl.max(v, 0) & 8191)
        tl.store(Ids + group * PER + i, tl.load(Map + (group % G) * N + rank))
        tl.store(Scores + group * PER + i, tl.load(X + beg + rank))
        v = tl.where(j == rank, 0, v)


def _pooled_ids(lib, logits, mapping, ids):
    """Retain 16 IDs per region. Only the draft shortlist changes."""
    _require(logits, (DEPTH, COMPACT), (FP,))
    _require(mapping, (COMPACT,), (torch.long,))
    _require(ids, (DEPTH, SHORTLIST), (torch.long,))
    lib.pool_ids.argtypes = [C.c_void_p] * 4
    check(lib.pool_ids(*pointers(logits, mapping, ids)))


def prices(*, adaptive):
    """Costs selected on 60 development prompts, with no knowledge of the next target ID.

    Each row gives inverse temperature, transition strength, log-mass weight,
    logit-gap weight and an extra cost per level. Index first by pass history
    (initial, up to eight decisions, longer) and then by current parent depth
    (root, levels 1–3, levels 4+).
    """
    initial = [1 / 1.65, 1.0, 1.0, 1.15, 0.12]
    short = [1 / 1.7, 1.05, 1.0, 1.0, 0.0]
    long = [
        [1 / 2.25, 1.0, 0.85, 1.4, 0.0],
        [1 / 1.15, 1.2, 1.0, 0.85, 0.0],
        [1 / 1.65, 1.0, 0.85, 0.7, 0.12],
    ]
    if adaptive:
        return [[initial] * 3, [short] * 3, long]
    return [[initial] * 3 for _ in range(3)]


class Tree(Search):
    def __init__(self, p, work, *, costs=None, pair_bonus=0.0, parallel_prices=False):
        super().__init__(p.products.lib, None)
        self.plan_lib = C.CDLL(str((work / "spine.so").resolve()))
        self.plan_lib.setup.argtypes = [C.c_int] * 3
        self.plan_lib.plan_tree.argtypes = [C.c_void_p] * 7 + [C.c_int, C.c_float]
        check(self.plan_lib.setup(WIDTH, DEPTH, SHORTLIST))
        self.costs = None
        if costs is not None:
            terms = torch.tensor(costs, dtype=torch.float32, device="cpu")
            if (
                terms.shape != (3, 3, 5)
                or not torch.isfinite(terms).all()
                or (terms < 0).any()
                or (terms[..., 0] == 0).any()
            ):
                raise ValueError("Invalid tree prices")
            self.costs = terms.cuda()
            self.plan_lib.plan_priced.argtypes = [C.c_void_p] * 9
        self.pairs = None
        if pair_bonus:
            if self.costs is None or not math.isfinite(pair_bonus) or pair_bonus < 0:
                raise ValueError("A finite positive pair bonus requires scheduled prices")
            self.pair_bonus = float(pair_bonus)
            self.pairs = torch.empty((WIDTH, 2), dtype=torch.int32, device="cuda")
            self.plan_lib.save_pairs.argtypes = [C.c_void_p] * 5
            self.plan_lib.plan_recycled.argtypes = [C.c_void_p] * 10 + [C.c_float]
        self.price_table = None
        if parallel_prices:
            if self.pairs is None:
                raise ValueError("Parallel prices require pair reuse")
            # Each possible parent has 128 child logit gaps and a common cost.
            self.price_table = torch.empty(
                DEPTH * SHORTLIST * (SHORTLIST + 1), device="cuda", dtype=torch.float32
            )
            self.plan_lib.plan_parallel.argtypes = [
                *self.plan_lib.plan_recycled.argtypes,
                C.c_void_p,
            ]

    def reset(self, prompt, first, limit):
        super().reset(prompt, first, limit)
        if self.costs is not None:
            # The commit kernel overwrites this count after every pass, even
            # for prompt lookups. Never carry it across request boundaries.
            self.result[:1].zero_()

    def commit(self, tree, choices, pos, lengths, root, cache, eos):
        super().commit(tree, choices, pos, lengths, root, cache, eos)
        if self.pairs is not None:
            # Record only token IDs. Qwen's verification and the committed KV
            # prefix are independent of any hints used to propose the next tree.
            check(self.plan_lib.save_pairs(*pointers(self.pairs, tree, self.parents, choices)))

    def plan(self, root, ids, values, bias, tree, *, query):
        if (
            root.numel() < 1
            or root.dtype != torch.long
            or tree.shape != (3, WIDTH)
            or tree.dtype != torch.long
            or ids.shape != (DEPTH, SHORTLIST)
            or ids.shape != values.shape
            or bias.shape != (DEPTH, SHORTLIST, SHORTLIST)
            or query.shape != (DEPTH, 512)
            or query.dtype != torch.float32
            or ids.dtype != torch.long
            or bias.dtype != BF
            or values.dtype != BF
        ):
            raise ValueError("Unexpected conditional draft dimensions")
        args = (root, ids, values, bias, tree, self.parents)
        if self.costs is None:
            check(self.plan_lib.plan_tree(*pointers(*args), WIDTH - 1, 1.4))
        elif self.price_table is not None:
            check(
                self.plan_lib.plan_parallel(
                    *pointers(*args, self.result, self.costs, self.pairs),
                    self.pair_bonus,
                    self.price_table.data_ptr(),
                )
            )
        elif self.pairs is not None:
            check(
                self.plan_lib.plan_recycled(
                    *pointers(*args, self.result, self.costs, self.pairs),
                    self.pair_bonus,
                )
            )
        else:
            check(self.plan_lib.plan_priced(*pointers(*args, self.result, self.costs)))


def _pack_bridge(w, multiplier):
    v = w.float()
    scale = v.abs().amax().clamp_min(1.0e-12) / 448.0
    return (v / scale).to(torch.float8_e4m3fn).contiguous(), scale / multiplier


def _project_bridge(x, packed, one):
    weight, scale = packed
    return torch._scaled_mm(x, weight.t(), one, scale, out_dtype=BF, use_fast_accum=True)


def _fragments(weight, scale):
    """Pack each 8 by 32 E4M3 tile into 32 lanes of two four-byte registers."""
    n, k = weight.shape
    tiles = weight.view(torch.uint8).view(n // 8, 8, k // 32, 2, 4, 4)
    return tiles.permute(0, 2, 1, 4, 3, 5).contiguous(), scale


class Sender:
    """Project the previous code and gate its message inside a single block."""

    def __init__(self, lib, packed, bias, writes):
        self.lib = lib
        lib.bridge_send.argtypes = [C.c_void_p] * 7
        lib.bridge_write.argtypes = [C.c_void_p] * 6
        _require(packed, (1536, 1024), (BF,))
        _require(bias, (512,), (BF,))
        if len(writes) != 5:
            raise ValueError("Expected one message projection per draft layer")
        for w, scale in writes:
            _require(w, (4096, 512), (torch.float8_e4m3fn,))
            _require(scale, (), (torch.float32,))
        self.bias = bias
        self.send = _fragments(*_pack_bridge(packed, 8.0))
        self.writes = [_fragments(*w) for w in writes]

    def project(self, codes, messages, query):
        _require(codes, (WIDTH, 1024), (torch.float8_e4m3fn,))
        _require(messages, (WIDTH, 512), (torch.float8_e4m3fn,))
        if query is not None:
            _require(query, (DEPTH, 512), (torch.float32,))
        check(self.lib.bridge_send(*pointers(codes, *self.send, self.bias, messages, query)))

    def write(self, i, messages, rms, state):
        _require(messages, (WIDTH, 512), (torch.float8_e4m3fn,))
        _require(rms, (WIDTH,), (torch.float32,))
        _require(state, (WIDTH, 4096), (BF,))
        check(self.lib.bridge_write(*pointers(messages, *self.writes[i], rms, state)))


class Draft:
    attention = staticmethod(draft)
    fixed_inputs = None
    pooled = False
    low_reads = None
    sender = None

    def __init__(self, p, raw, work, fit):
        bridge = {
            k.split(".", 1)[1]: v.cuda()
            for k, v in raw.items()
            if k.startswith("selected_prefix_bridge.")
        }
        self.reads = [*bridge["early_read_weights"], bridge["read_weight"]]
        self.writes = bridge["feature_write_weights"]
        self.code = bridge["codebook"]
        self.packed = torch.cat(
            [bridge[k + ".weight"] for k in ("gate", "predecessor_gate", "prev")]
        )
        self.bias = bridge["gate.bias"]
        # Factor the sender and receiver terms so each pair of adjacent
        # shortlists can be scored by one batched matrix multiplication.
        self.send = F.linear(self.code * 32, self.packed[512:])
        self.gains = self.receiver_weights(p)
        self.search = Tree(p, work)
        weight = p.head.index_select(0, p.mapping)
        self.features = None
        if fit:
            scale = 768
        else:
            path = work / "spine.safetensors"
            self.signature = hashlib.sha256(path.read_bytes()).hexdigest()
            basis = load_file(path, device="cuda")
            self.features = basis["project"]
            if (
                self.features.shape != (4096, RANK)
                or self.features.dtype != BF
                or basis["dual"].shape != (4096, RANK)
                or basis["dual"].dtype != FP
            ):
                raise ValueError("Unexpected DSpine basis")
            weight = weight @ basis["dual"]
            scale = basis["amax"].item()
        self.head = Matrix(p.feature4.lib, weight, WIDTH, scale).streamed()

    def receiver_weights(self, p):
        return torch.cat([(b.to(BF) * p.final_norm) @ self.writes[4] for b in p.head.split(8192)])

    def corrected(self, p, path, *, learn_masks=False):
        """Bind only the fitted draft weights. Keep the original draft intact for ablations."""
        values = load_file(path, device=str(self.bias.device))
        masks = values.pop("masking") if learn_masks and "masking" in values else None
        if set(values) != {"writes", "bias"} or (learn_masks and masks is None):
            raise ValueError("Expected only the requested DSpine bridge and mask tensors")
        draft = copy.copy(self)
        if masks is not None:
            draft.fixed_inputs = first.mask_rows(masks, p.draft_blocks[0].qkv, p.dlayers[0].before)
        for name, value in values.items():
            source = getattr(self, name)
            if value.shape != source.shape or value.dtype != BF or not torch.isfinite(value).all():
                raise ValueError(f"Invalid bridge tensor {name}")
            setattr(draft, name, value)
        # The edge scorer factors the last write matrix into the receiver table.
        # The sender depends only on the unchanged codebook and gate weights.
        draft.gains = draft.receiver_weights(p)
        draft.bridge_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        return draft

    def fp8_bridge(self, p):
        """Quantize the draft read and write projections after binding the fit."""
        draft = copy.copy(self)
        draft.one = p.products.one
        draft.low_reads = [_pack_bridge(w, 4.0) for w in self.reads]
        draft.low_writes = [_pack_bridge(w, 1.0) for w in self.writes]
        return draft

    def fuse_messages(self, lib):
        if self.low_reads is None:
            raise ValueError("Fused messages require an FP8 bridge")
        # Leave the BF16 edge scorer and its candidate-specific terms intact.
        self.sender = Sender(lib, self.packed, self.bias, self.low_writes)

    def bridge(self, x, i, root, residual=None):
        a = x[0]
        low = self.low_reads is not None
        # The edge scorer still needs the full BF16 state at the final layer.
        unit = torch.empty_like(a) if not low or i == 4 else None
        rms = torch.empty(WIDTH, device=a.device, dtype=torch.float32)
        if low:
            small = torch.empty_like(a, dtype=torch.float8_e4m3fn)
            _unit[(WIDTH,)](a, unit, rms, residual, small, num_warps=8)
            code = _project_bridge(small, self.low_reads[i], self.one)
        else:
            _unit[(WIDTH,)](a, unit, rms, residual, num_warps=8)
            code = F.linear(unit, self.reads[i])
        messages = torch.empty(
            (WIDTH, 512), device=a.device, dtype=torch.float8_e4m3fn if low else BF
        )
        query = torch.empty((DEPTH, 512), device=a.device, dtype=torch.float32) if i == 4 else None
        if self.sender is not None:
            packed = torch.empty_like(code, dtype=torch.float8_e4m3fn)
            _code[(WIDTH,)](code, self.code, root, packed, num_warps=4)
            self.sender.project(packed, messages, query)
            self.sender.write(i, messages, rms, a)
        else:
            _code[(WIDTH,)](code, self.code, root, num_warps=4)
            values = F.linear(code, self.packed)
            _message[(WIDTH,)](values, self.bias, messages, query, low, num_warps=2)
            delta = (
                _project_bridge(messages, self.low_writes[i], self.one)
                if low
                else F.linear(messages, self.writes[i])
            )
            _inject[(WIDTH * 8,)](a, rms, delta, num_warps=2)
        return unit[1:] if unit is not None else None, query

    def propose(self, p, *, positions=None):
        pos = p.pos if positions is None else positions
        rot = [r.index_select(1, pos) for r in p.rot[BF]]
        if p.cached_inputs:
            x, initial = first.lookup(p.buf, p.embedding, p.first_draft, fixed=self.fixed_inputs)
        else:
            x = F.embedding(p.buf, p.embedding).to(BF)
            initial = None
        for i, (layer, block) in enumerate(zip(p.dlayers, p.draft_blocks, strict=True)):
            if i == 0 and initial is not None:
                packed = initial
            else:
                packed, _ = block.qkv.norm(x, layer.before)
            if self.attention is None:
                q = block.out.draft_rotate(packed, layer.norms, rot, pos, layer.cache)
                att = block.out.draft_attention(q, layer.cache, pos)
            else:
                q = K.qkv(packed.to(BF), layer.norms, rot, pos, layer.cache)
                y = self.attention(q, layer.cache, pos, causal=True)
                att = block.out.project(y.view(WIDTH, -1))
            if p.fuse_draft:
                delta, x = block.gate_up.mlp(x, layer.after, att, block.down)
                state, query = self.bridge(x, i, p.buf, delta)
            else:
                x = x + att.to(BF)
                up, _ = block.gate_up.norm(x, layer.after)
                x = x + block.down.gate(up).to(BF)
                state, query = self.bridge(x, i, p.buf)
        hidden = K.draft_norm(x, p.final_norm)[0]
        if self.features is None:
            self.activations = hidden[1:]
        projected = hidden @ self.features if self.features is not None else hidden
        approximate = self.head.project(projected)[0, 1:]
        ids = torch.empty((DEPTH, SHORTLIST), device=x.device, dtype=torch.long)
        scores = torch.empty_like(ids, dtype=BF)
        if self.pooled:
            _pooled_ids(self.search.plan_lib, approximate, p.mapping, ids)
        else:
            _proposal_ids[(DEPTH * BUCKETS,)](
                approximate,
                p.mapping,
                ids,
                scores,
                BUCKETS,
                2,
                triton.next_power_of_2(COMPACT // BUCKETS),
                num_warps=2,
            )
        left = torch.empty((DEPTH, SHORTLIST, 512), device=x.device, dtype=BF)
        right = torch.empty_like(left)
        grid = (DEPTH * SHORTLIST,)
        _edges[grid](p.buf, ids, self.send, self.gains, query, left, right, SHORTLIST, num_warps=4)
        # The last bridge is recomputed for each possible parent. The
        # unconditioned term therefore uses the state before this bridge.
        stop_a, stop_b = p.eos if p.exclude_draft_stops else (-1, -1)
        _base_score[grid](
            state, p.final_norm, p.head, ids, scores, SHORTLIST, stop_a, stop_b, num_warps=4
        )
        bias = torch.bmm(left, right.transpose(1, 2))
        p.search.plan(p.buf, ids, scores, bias, p.tree, query=query)


def read_backbone(work):
    """Verify CPU inputs before any of the layers are installed on the GPU."""
    path = work / "spine"
    for file, sha in HASHES.items():
        verify(path / file, sha)
    cfg = json.loads((path / "config.json").read_bytes())["dflash_config"]
    return cfg, load_file(path / "model.safetensors", device="cpu")


def install(base, work, *, fit=False, lib=None, backbone=None):
    cfg, raw = read_backbone(work) if backbone is None else backbone
    if (
        cfg["target_layer_ids"] != base.features
        or cfg["mask_token_id"] != base.mask
        or not cfg["draft_block_causal"]
    ):
        raise ValueError("Incompatible DSpine features or mask")
    p = copy.copy(base)
    p.install_backbone(raw, 16)
    p.buf = torch.full((1, WIDTH), p.mask, device="cuda", dtype=torch.long)
    if lib is None:
        lib = base.feature4.lib
    p.draft_blocks = []
    for i in range(5):

        def read(name, i=i):
            return raw[f"layers.{i}.{name}"].to("cuda", FP)

        p.draft_blocks.append(Block.pack(lib, read, WIDTH, (96, 96, 96, 640)))
    p.feature4 = Matrix(lib, p.fc.half(), WIDTH, 1300)
    p.context4 = Matrix(lib, p.kv.half(), WIDTH, 192)
    p.spine = Draft(p, raw, work, fit)
    return p

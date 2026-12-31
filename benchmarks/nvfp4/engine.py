"""NVFP4 decode and FP8 prompt processing for DSpark with PCTree."""

import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors import safe_open

from benchmarks.forktree import kernels as K
from benchmarks.forktree.engine import BF, FP, Prototype
from benchmarks.forktree.native import WIDTH
from benchmarks.pctree.markov import DEPTH
from benchmarks.pctree.parallel import COMPACT, vocabulary

from . import first, output, prefill
from .attention import draft
from .calibration import NAMES, load_calibration
from .matrix import Matrix
from .search import interleave


@dataclass
class Block:
    qkv: Matrix
    out: Matrix
    gate_up: Matrix
    down: Matrix

    def streamed(self, *, parallel=False):
        return Block(
            self.qkv.streamed(parallel=parallel),
            self.out.streamed(parallel=parallel),
            self.gate_up.streamed(),
            self.down.streamed(parallel=parallel),
        )

    @classmethod
    def pack(cls, lib, read, rows, ranges):
        def project(names, amax):
            weights = [read(name + "_proj.weight") for name in names]
            w = weights[0] if len(weights) == 1 else torch.cat(weights)
            return Matrix(lib, w, rows, amax)

        return cls(
            project(["self_attn.q", "self_attn.k", "self_attn.v"], ranges[0]),
            project(["self_attn.o"], ranges[1]),
            project(["mlp.gate", "mlp.up"], ranges[2]),
            project(["mlp.down"], ranges[3]),
        )


class Engine(Prototype):
    """The caches, ordered tree and commit are shared. Prefill always uses FP8.

    Pack once after installing DSpark. Shallow copies can capture different
    graphs. Run one request at a time because the scratch buffers are shared.
    """

    # Avoid thousands of short-lived tuples and lists per long prompt.
    packed_prompt = True
    cached_inputs = False
    target4 = False
    draft4 = False
    deferred = False
    basis = None
    tiled = False
    match_rows = False
    context_stream = None
    prompt_stream = None
    fused = False
    fuse_draft = False
    exclude_draft_stops = False
    native_rotary = False
    proposal = None
    spine = None
    use_buckets = False
    reduced_first = False
    prompt_gate = 0
    plans = None
    prompt_plans = None
    prompt_graphs = None

    def close(self):
        if self.plans is not None:
            torch.cuda.synchronize()
            self.plans.close()
        super().close()

    def prefill(self, prompt):
        return prefill.prefill(self, prompt) if self.tiled else super().prefill(prompt)

    def calibration_buffers(self, lib):
        # The calibrated files already contain every packed weight. Use
        # the FP8 layer's metadata to check the original FP16 range.
        return [
            Block(*(Matrix._calibration_buffer(lib, getattr(layer, name)) for name in NAMES))
            for layer in self.layers
        ]

    def pack_target(self, lib, *, calibration=None):
        if calibration is not None:
            blocks = self.calibration_buffers(lib)
            load_calibration(calibration, blocks)
            self.target_blocks = blocks
        else:
            self._pack_uncalibrated(lib)
        self.head4 = Matrix(lib, self.head, WIDTH, self.dhead.activation.item() * 448)

    def _pack_uncalibrated(self, lib):
        # Local quantization needs the original FP16 matrices.
        files = json.loads((self.model / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.target_blocks = []
        for i, layer in enumerate(self.layers):

            def read(key, i=i):
                name = f"model.layers.{i}.{key}"
                with safe_open(self.model / files[name], framework="pt", device="cpu") as file:
                    return file.get_tensor(name).to("cuda", FP)

            # Recover each calibrated range from the FP8 scale (amax / 448).
            matrices = (layer.qkv, layer.out, layer.gate_up, layer.down)
            ranges = [m.activation.item() * 448 for m in matrices]
            self.target_blocks.append(Block.pack(lib, read, WIDTH, ranges))

    def pack_draft(self, lib, path, markov):
        # Tensor ranges set the upper limit of the block scaling factors.
        # Each group of 16 values gets its own scale within that range.
        ranges = (96, 96, 96, 640)
        self.draft_blocks = []
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as file:
            for i in range(len(self.dlayers)):

                def read(key, i=i):
                    return file.get_tensor(f"layers.{i}.{key}").to("cuda", FP)

                self.draft_blocks.append(Block.pack(lib, read, DEPTH, ranges))
        self.mapping = interleave(vocabulary(markov[0], self.eos, COMPACT))
        self.draft_head4 = Matrix(lib, self.head.index_select(0, self.mapping), DEPTH, 768)

        self.feature4 = Matrix(lib, self.fc.half(), WIDTH, 1300)
        self.context4 = Matrix(lib, self.kv.half(), WIDTH, 192)

    def _features(self, hidden, pos, rot, *, prefill=False):
        if prefill or not self.draft4:
            return super()._features(hidden, pos, rot, prefill=prefill)
        if self.context_stream is None:
            z = self.feature4.project(torch.cat(hidden, -1)[0])
            h = K.draft_norm(z.to(BF), self.hidden_norm)
            ctx = self.context4.project(h[0]).to(BF)
        else:
            z = self.feature4.draft_context(*hidden)
            h = K.draft_norm(z, self.hidden_norm, round_bf16=True)
            ctx = self.context4.draft_context(h)
        K.write_pair(ctx, self.knorm, rot, pos, self.cache[-2 * len(self.dlayers) :].view(BF))

    def _draft(self):
        if self.spine is not None:
            return self.spine.propose(self)
        if not self.draft4:
            return super()._draft()
        pos = self.pos[:DEPTH]
        rot = [t.index_select(1, pos) for t in self.rot[BF]]
        x = F.embedding(self.buf, self.embedding).to(BF)
        for layer, block in zip(self.dlayers, self.draft_blocks, strict=True):
            z, _ = block.qkv.norm(x, layer.before)
            q = K.qkv(z.to(BF), layer.norms, rot, pos, layer.cache)
            y = draft(q, layer.cache, pos)
            x = x + block.out.project(y.view(DEPTH, -1)).to(BF)
            h, _ = block.gate_up.norm(x, layer.after)
            x = x + block.down.gate(h).to(BF)
        if self.proposal is None:
            logits, _ = self.draft_head4.norm(x, self.final_norm)
            scores = logits[0].to(BF)
        else:
            project, small_head, _ = self.proposal
            hidden = K.draft_norm(x, self.final_norm)[0]
            scores = (small_head.project(hidden @ project)[0].to(BF), hidden, self.head)
        self.search.plan(self.buf, scores, self.tree)

    def _paths(self):
        if not self.ordered:
            return None
        if self.match_rows:
            return self.target_blocks[0].out.match_paths(self.tree, self.pos)
        return K.paths(self.tree)

    def _verify(self):
        if not self.target4:
            return super()._verify()
        positions = self.pos[:1] + self.tree[1]
        rot = [a.index_select(1, positions) for a in self.rot[FP]]
        paths = self._paths()
        if self.cached_inputs:
            x, initial = first.lookup(self.tree[0:1], self.embedding, self.first_target)
        else:
            x = F.embedding(self.tree[0:1], self.embedding)
            initial = None
        hidden = []
        residual = None
        for i, (layer, block) in enumerate(zip(self.layers, self.target_blocks, strict=True)):
            # Each layer needs the preceding sum for its input and residual.
            # The deferred variant writes both that sum and packed QKV input
            # in a single normalization kernel. The last sum has no next layer.
            if i == 0 and initial is not None:
                z = initial
            else:
                z, x = block.qkv.norm(x, layer.before, residual)
            if i - 1 in self.features:
                hidden.append(x)
            cache = layer.cache
            if self.native_rotary:
                q = block.qkv.rotate(z, layer.norms, rot, self.pos, cache)
            else:
                q = K.qkv(z, layer.norms, rot, self.pos, cache)
            if self.tiled:
                att = block.out.attend(q, cache, self.pos, self.tree, paths, paired=self.fused)
            else:
                if self.ordered:
                    y = K.ordered(q, cache.keys, cache.values, self.pos, self.tree, paths)
                else:
                    # Audit in contiguous chunks without the sparse tree gather.
                    y = K.attention(q, cache.keys, cache.values, self.tree[2], self.pos, WIDTH)
                att = block.out.project(y.view(WIDTH, -1))
            if self.fused:
                residual, x = block.gate_up.mlp(x, layer.after, att, block.down)
            else:
                h, x = block.gate_up.norm(x, layer.after, att)
                residual = block.down.gate(h)
            if not self.deferred:
                x = x + residual
                residual = None
        if residual is not None:
            x = x + residual
        self._score_and_cache(x, hidden, positions)
        if self.device_search:
            self.search.commit(
                self.tree, self.choices, self.pos, self.lengths, self.buf, self.cache, self.eos
            )

    def _score_and_cache(self, x, hidden, positions):
        # DSpine needs five earlier Qwen states, independently of the
        # final normalization and LM head. Join before commit selects KV
        # rows. Keep hidden and positions alive until both streams meet.
        if self.context_stream is not None:
            self.context_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.context_stream):
                self._prepare_context(hidden, positions)
        last = self.normalize(x, self.norm)[0]
        self.choices = self._verify_scores(last)
        self._finish_context(hidden, positions)

    def _prepare_context(self, hidden, positions):
        self._features(hidden, self.pos, [a.index_select(1, positions) for a in self.rot[BF]])

    def _finish_context(self, hidden, positions):
        if self.context_stream is None:
            self._prepare_context(hidden, positions)
        else:
            torch.cuda.current_stream().wait_stream(self.context_stream)

    def _verify_scores(self, last):
        if not self.target4:
            return super()._verify_scores(last)
        return self._score(last)

    @staticmethod
    def _shortlist_input(last, features):
        # Changing the row count can change the cuBLAS reduction order and
        # move a candidate across the shortlist boundary. Keep the standard
        # 32-row product even when a width experiment uses more or fewer rows.
        rows = len(last)
        if rows == WIDTH:
            return last @ features
        pad = -rows % WIDTH
        if pad:
            last = F.pad(last, (0, 0, 0, pad))
        return torch.cat([chunk @ features for chunk in last.split(WIDTH)])[:rows]

    def _score(self, last):
        if self.basis is None:
            approx = self.head4.project(last)[0]
        else:
            features, matrix, _ = self.basis
            approx = matrix.project(self._shortlist_input(last, features))[0]
        if self.deferred:
            return output.choose(self.head4.lib, last, approx, self.head, buckets=self.use_buckets)
        return K.choose(last, approx, self.head)

"""Prepack a fixed batch-one Qwen projection for the native SM120a kernels."""

import copy
import ctypes as C
import math
from functools import cache, partial

import torch

from benchmarks.forktree.engine import SPAN
from benchmarks.forktree.native import check, pointers

FP, BF = torch.float16, torch.bfloat16
COMMON = {(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288)}
SHAPES = {
    15: COMMON | {(98304, k) for k in (1024, 1280, 1536, 2048, 4096)},
    32: COMMON
    | {
        (98304, 1536),
        (98304, 4096),
        (151936, 1536),
        (151936, 2560),
        (151936, 4096),
        (4096, 20480),
        (10240, 4096),
    },
}


def library(work):
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This experiment requires an SM120 GPU")
    lib = C.CDLL(str((work / "nvfp4.so").resolve()))
    p, i, f = C.c_void_p, C.c_int, C.c_float
    lib.quantize.argtypes = [p] * 4 + [i, i, f, i]
    lib.rms.argtypes = [p] * 7 + [i, f, i, i]
    lib.gate.argtypes = [p] * 4 + [i, f, i]
    lib.project.argtypes = [p] * 6 + [i, i, i, f]
    lib.stream_project.argtypes = lib.project.argtypes
    lib.select32.argtypes = [p] * 4
    lib.tree_pack.argtypes = [p] * 9 + [f, i]
    lib.fast_project.argtypes = lib.project.argtypes
    lib.gate_up.argtypes = [p] * 7 + [f, f]
    return lib


@cache
def _bind_staged(lib):
    """Only require these entry points when capturing a staged graph."""
    p, i, f = C.c_void_p, C.c_int, C.c_float
    lib.staged_project.argtypes = [i, *lib.project.argtypes]
    lib.staged_gate.argtypes = [i, *lib.gate_up.argtypes]
    lib.staged_norm.argtypes = [i] + [p] * 7 + [f, p]
    lib.staged_rotary.argtypes = [p] * 11
    lib.staged_attention.argtypes = [p] * 9 + [f, p]


@cache
def _bind_staged_draft(lib):
    _bind_staged(lib)
    lib.staged_draft_gate.argtypes = lib.staged_gate.argtypes
    lib.staged_draft_norm.argtypes = lib.staged_norm.argtypes


MATCHED_SHAPE = (33, 64)  # 16 int4 descriptors, then 32 padded rows of KV offsets


@cache
def _bind_matched(lib):
    _bind_staged(lib)
    lib.match_paths.argtypes = [C.c_void_p] * 4
    lib.matched_attention.argtypes = lib.staged_attention.argtypes


@cache
def _bind_draft_tiles(lib):
    lib.draft_rotary.argtypes = [C.c_void_p] * 11 + [C.c_int]
    lib.draft_attention.argtypes = [C.c_void_p] * 7 + [C.c_float, C.c_void_p]


@cache
def _bind_features(lib):
    lib.draft_features.argtypes = [C.c_void_p] * 11 + [C.c_float] * 2
    lib.draft_cache.argtypes = [C.c_void_p] * 7 + [C.c_float] * 2


def _storage(rows, k):
    # Tile-major, including the padding for the last draft tile.
    tiles = ((rows + 15) // 16, k // 64)
    return tuple(
        torch.empty((*tiles, size), device="cuda", dtype=torch.uint8) for size in (512, 64)
    )


def _require(x, shape, types=(FP, BF)):
    if (
        not x.is_cuda
        or x.shape != shape
        or x.dtype not in types
        or x.device.index != torch.cuda.current_device()
    ):
        raise ValueError(f"Expected CUDA shape {shape} with dtype in {types}")
    if x.data_ptr() % 16 or not x.is_contiguous():
        raise ValueError("Packed projections require aligned contiguous inputs")


def pack_six(scales, n, k):
    """Store E4M3 bytes losslessly or keep the whole matrix in its original layout.

    Each pair of tiles contains 16 groups of 8 bytes. The first four bytes
    of a group keep their low six bits and take two bits from the other
    four. One extra nibble per pair of bytes holds the remaining bits.
    The CUDA kernel restores the constant 01 prefix of every scale.
    """
    if (
        (n, k) not in COMMON
        or scales.shape != (n // 16, k // 64, 64)
        or scales.dtype != torch.uint8
        or not scales.is_contiguous()
    ):
        raise ValueError("Expected tiled E4M3 bytes for a target projection")
    lo, hi = torch.aminmax(scales)
    if lo.item() < 64 or hi.item() >= 128:
        return None
    # Pair the tiles that a block reads together. A gate column
    # accompanies the up column at the same feed-forward channel.
    if n == 24576:
        tiles = scales.view(2, n // 32, k // 64, 64).movedim(0, 2)
    elif n == 6144:
        tiles = scales.view(n // 16, k // 128, 2, 64)
    else:
        tiles = scales.view(n // 32, 2, k // 64, 64).transpose(1, 2)
    first, second = (tiles - 64).reshape(-1, 2, 8, 2, 4).unbind(3)
    words = first | (second << 6)
    if n == 24576:
        words = words.transpose(1, 2)
    extra = (second[:, 0] >> 2) | ((second[:, 1] >> 2) << 4)
    return torch.cat([words.reshape(-1, 16, 4), extra], dim=1).contiguous()


def stripe_down(bits, scales):
    """Place K tiles for concurrent output blocks together, keeping each 32-column pair intact."""
    if (
        bits.shape != (256, 192, 512)
        or scales.shape != (128 * 192, 24, 4)
        or any(t.dtype != torch.uint8 or not t.is_contiguous() for t in (bits, scales))
    ):
        raise ValueError("Expected compact 4096 by 12288 down projection")
    # [column block, column half, K stripe, tile, bytes] -> [stripe, block, tile, half, bytes].
    groups = bits.view(128, 2, 12, 16, 512).permute(2, 0, 3, 1, 4)
    factors = scales.view(128, 12, 16, 24, 4).transpose(0, 1)
    return groups.contiguous().view_as(bits), factors.contiguous().view_as(scales)


def stripe_mlp(bits, scales):
    """Store both columns of one K stripe together before starting the next block."""
    if any(t.dtype != torch.uint8 or not t.is_contiguous() for t in (bits, scales)):
        raise ValueError("Expected contiguous compact projection bytes")
    if bits.shape == (1536, 64, 512) and scales.shape == (768 * 64, 24, 4):
        # Gate and up start as two separate weight planes. Subdivide K into two stripes.
        groups = bits.view(2, 768, 2, 32, 512).transpose(0, 2)
        factors = scales.view(768, 2, 32, 24, 4).transpose(0, 1)
    elif bits.shape == (256, 192, 512) and scales.shape == (128 * 192, 24, 4):
        # Start with stripe_down's 16-tile stripes. Split them into two stripes of eight.
        groups = bits.view(12, 128, 2, 8, 2, 512).permute(0, 2, 1, 4, 3, 5)
        factors = scales.view(12, 128, 2, 8, 24, 4).transpose(1, 2)
    else:
        raise ValueError("Expected 32-row Qwen MLP projections with six-bit scales")
    return groups.contiguous().view_as(bits), factors.contiguous().view_as(scales)


class Layouts:
    """Share derived tiles of immutable weight tensors for one multi-policy comparison."""

    def __init__(self):
        self.pack_six = cache(pack_six)
        self.stripe_down = cache(stripe_down)
        self.stripe_mlp = cache(stripe_mlp)


def _check_projection(weights, rows, dtype):
    if weights.shape not in SHAPES.get(rows, ()):
        raise ValueError(f"Unsupported projection {rows} x {tuple(weights.shape)}")
    _require(weights, weights.shape, (dtype,))


def original_peak(scale):
    """Invert Linear.pack's FP32 division by 448, rounding back to the FP16 peak."""
    if scale.dtype != torch.float32:
        raise ValueError("Expected FP32 weight scales")
    return (scale * 448).to(FP)


class Matrix:
    """One resident matrix, its own activation scratch space and fixed tensor scales.

    Each 16-value block also has an E4M3 scale. The product of the two tensor
    scales is applied after FP32 accumulation and before rounding to FP16.
    """

    def __init__(self, lib, weights, rows, activation_amax):
        _check_projection(weights, rows, FP)
        self._allocate(lib, weights.shape, rows, weights.abs().amax().item(), activation_amax)
        check(lib.quantize(*pointers(weights, *self.w), self.n, self.k, 1 / self.weight_scale, 2))

    @classmethod
    def _calibration_buffer(cls, lib, projection):
        """Allocate a 32-row decode matrix for an immediate calibrated load."""
        weights = projection.weight
        _check_projection(weights, 32, torch.float8_e4m3fn)
        matrix = cls.__new__(cls)
        matrix._allocate(
            lib,
            weights.shape,
            32,
            original_peak(projection.scale).item(),
            projection.activation.item() * 448,
        )
        return matrix

    def _allocate(self, lib, shape, rows, weight_amax, activation_amax):
        self.n, self.k = shape
        self.lib = lib
        self._multiply = lib.project
        self.adaptive = False
        self.rows = rows
        self.padded = 16 if rows == 15 else 32
        # The largest representable positive value is 448 * 6 times the tensor scale.
        self.weight_scale = weight_amax / (448 * 6)
        self.activation_scale = float(activation_amax) / (448 * 6)
        if not all(math.isfinite(x) and x > 0 for x in (self.weight_scale, self.activation_scale)):
            raise ValueError("Tensor scales must be positive and finite")
        self.w = _storage(self.n, self.k)
        self.x = _storage(rows, self.k)
        if self.rows != self.padded:
            for t in self.x:
                t.zero_()

    scale_bits = 8
    staged = False
    staged_draft = False
    share_ancestors = False
    prefix_tiles = False
    prefetch_gate = False
    striped = False
    striped_mlp = False
    tuned_qkv = False
    output_bits = None
    prefetch_qkv = False

    def streamed(self, *, parallel=False):
        """Change cache priority at capture time. The packed data and math stay identical."""
        if self.staged or self.scale_bits != 8:
            raise ValueError("Build views from the original scale bytes")
        view = copy.copy(self)
        if parallel and (
            self.rows != 32 or (self.n, self.k) not in ((6144, 4096), (4096, 4096), (4096, 12288))
        ):
            raise ValueError("Unsupported parallel reduction shape")
        view._multiply = self.lib.fast_project if parallel else self.lib.stream_project
        return view

    def compact_scales(self, layouts=None):
        """Recode just this 32-row view before graph capture."""
        if self.staged or self.rows != 32 or self.scale_bits != 8:
            raise ValueError("Expected a 32-row matrix with full scale bytes")
        pack = layouts.pack_six if layouts else pack_six
        packed = pack(self.w[1], self.n, self.k)
        if packed is not None:
            self.scale_bits = 6
            self.w = self.w[0], packed
            self._multiply = self.lib.six_project
            self._multiply.argtypes = self.lib.project.argtypes

    def stripe_down(self, layouts=None):
        if self.staged or self.rows != 32 or self.scale_bits != 6 or self.striped:
            raise ValueError("Reorder an unstriped 32-row compact down projection")
        stripe = layouts.stripe_down if layouts else stripe_down
        self.w = stripe(*self.w)
        self.striped = True
        self._multiply = self.lib.stripe_down
        self._multiply.argtypes = self.lib.project.argtypes

    def order_mlp(self, layouts=None):
        """Use narrower K stripes for the final staged four-bit verifier."""
        if not self.staged or self.staged_draft or not self.adaptive or self.striped_mlp:
            raise ValueError("Expected a staged verifier MLP in its initial layout")
        if self.scale_bits != 6:
            return
        # Resolve both entry points before changing the in-memory layout.
        self.lib.striped_gate.argtypes = self.lib.gate_up.argtypes
        self.lib.striped_mlp_down.argtypes = self.lib.project.argtypes
        reorder = layouts.stripe_mlp if layouts else stripe_mlp
        self.w = reorder(*self.w)
        self.striped_mlp = True
        if self.k == 12288:
            self._multiply = self.lib.striped_mlp_down

    def stage_verifier(self):
        self._stage(draft=False)

    def stage_draft(self):
        self._stage(draft=True)

    def _stage(self, *, draft):
        """Select the 32-row graph after packing weights and before capture."""
        if self.striped_mlp:
            raise ValueError("Cannot rebind kernels after reordering the verifier MLP")
        if self.rows != 32 or (self.n, self.k) not in COMMON:
            raise ValueError("Staged kernels require a 32-row layer projection")
        if self.k == 12288 and self.striped != (self.scale_bits == 6):
            raise ValueError("The packed down projection must use striped weights")
        if draft:
            if self.adaptive:
                raise ValueError("Expected draft activation scaling")
            _bind_staged_draft(self.lib)
        elif self.adaptive != (self.n == 24576 or self.k == 12288):
            raise ValueError("Expected target activation scaling")
        else:
            _bind_staged(self.lib)
        if self.n != 24576:
            self._multiply = partial(self.lib.staged_project, int(self.scale_bits == 6))
        self.staged = True
        self.staged_draft = draft

    def retime_qkv(self):
        """Use the measured 32-row schedules when all scales fit in six bits."""
        if not self.staged or self.n != 6144:
            raise ValueError("Expected staged QKV")
        if self.scale_bits == 6:
            self.lib.tuned_qkv.argtypes = [C.c_int, *self.lib.project.argtypes]
            self._multiply = partial(self.lib.tuned_qkv, int(self.staged_draft))
            self.tuned_qkv = True

    def draft_context(self, *inputs):
        """Pack the five taps or their normalized projection for DSpine."""
        if self.rows != 32 or self.scale_bits != 8:
            raise ValueError("Expected 32 draft feature rows and uncompressed scales")
        _bind_features(self.lib)
        if (self.n, self.k, len(inputs)) == (4096, 20480, 5):
            op, dtype = self.lib.draft_features, FP
        elif (self.n, self.k, len(inputs)) == (10240, 4096, 1):
            op, dtype = self.lib.draft_cache, BF
        else:
            raise ValueError("Expected five target states or one normalized draft state")
        for x in inputs:
            _require(x, (1, 32, 4096), (dtype,))
        out = torch.empty((1, 32, self.n), device=inputs[0].device, dtype=FP)
        check(
            op(
                *pointers(*inputs, *self.x, *self.w, out),
                1 / self.activation_scale,
                self.weight_scale * self.activation_scale,
            )
        )
        return out

    def _project(self):
        out = torch.empty((1, self.padded, self.n), device="cuda", dtype=FP)
        check(
            self._multiply(
                *pointers(*self.x, *self.w, out),
                self.padded,
                self.n,
                self.k,
                self.weight_scale * self.activation_scale,
            )
        )
        return out[:, : self.rows]

    def project(self, x):
        _require(x, (self.rows, self.k))
        check(
            self.lib.quantize(
                *pointers(x, *self.x),
                self.rows,
                self.k,
                1 / self.activation_scale,
                int(x.dtype == BF),
            )
        )
        return self._project()

    def _pack_normalized(self, x, weight, residual):
        if self.k != 4096:
            raise ValueError("RMSNorm expects 4096 channels")
        _require(x, (1, self.rows, self.k))
        _require(weight, (self.k,), (x.dtype,))
        if residual is not None:
            _require(residual, x.shape, (FP,))
            if x.dtype == BF and self.adaptive:
                raise ValueError("The BF16 draft uses unrefined activation scales")
        out = x if residual is None else torch.empty_like(x)
        if self.staged_draft:
            qkv = self.n == 6144
            if x.dtype != BF or self.n not in (6144, 24576) or qkv != (residual is None):
                raise ValueError("Expected a BF16 draft QKV input or gate with an FP16 residual")
            check(
                self.lib.staged_draft_norm(
                    int(qkv),
                    *pointers(x, residual, weight, out, *self.x),
                    1 / self.activation_scale,
                    self.w[int(qkv)].data_ptr(),
                )
            )
            return out
        qkv = self.prefetch_qkv and residual is not None
        if self.prefetch_gate or qkv:
            if qkv:
                if (self.rows, self.n) != (32, 6144) or self.adaptive or x.dtype != FP:
                    raise ValueError("QKV prefetch requires a 32-row target attention projection")
                shape = (12288, 24, 4) if self.scale_bits == 6 else (384, 64, 64)
                _require(self.w[1], shape, (torch.uint8,))
                op = self.lib.qkv_rms
                data = self.w[1]
            else:
                if (
                    (self.rows, self.n) != (32, 24576)
                    or residual is None
                    or self.adaptive != (x.dtype == FP)
                ):
                    raise ValueError("Gate prefetch requires a 32-row target or draft MLP")
                op = self.lib.gate_rms if self.adaptive else self.lib.draft_gate_rms
                data = self.w[0]
            if self.staged:
                op = partial(self.lib.staged_norm, int(qkv))
            else:
                op.argtypes = [C.c_void_p] * 7 + [C.c_float, C.c_void_p]
            check(
                op(
                    *pointers(x, residual, weight, out, *self.x),
                    1 / self.activation_scale,
                    data.data_ptr(),
                )
            )
            return out
        check(
            self.lib.rms(
                *pointers(x, residual, weight, out, *self.x),
                self.rows,
                1 / self.activation_scale,
                int(x.dtype == BF),
                int(self.adaptive),
            )
        )
        return out

    def norm(self, x, weight, residual=None):
        out = self._pack_normalized(x, weight, residual)
        return self._project(), out

    # The standalone width sweep binds a different, capacity-checked kernel.
    verifier_rows = 32

    def gate_kernel(self, *, draft=False):
        if self.staged:
            if draft != self.staged_draft:
                raise ValueError("Activation type differs from staged gate")
            if self.striped_mlp:
                return self.lib.striped_gate
            op = self.lib.staged_draft_gate if draft else self.lib.staged_gate
            return partial(op, int(self.scale_bits == 6))
        if draft:
            op = self.lib.six_draft_gate if self.scale_bits == 6 else self.lib.draft_gate
        elif self.scale_bits == 6:
            op = self.lib.six_gate_up
        else:
            return self.lib.gate_up
        op.argtypes = self.lib.gate_up.argtypes
        return op

    def mlp(self, x, weight, residual, down):
        """Pack the SwiGLU result directly into the down projection input."""
        draft = x.dtype == BF
        if (
            (self.rows, self.n, self.k) != (self.verifier_rows, 24576, 4096)
            or (down.rows, down.n, down.k) != (self.verifier_rows, 4096, 12288)
            or draft == self.adaptive
            or draft == down.adaptive
            or (draft and self.rows != 32)
            or residual is None
        ):
            raise ValueError("Use calibrated FP16 target or unrefined BF16 draft projections")
        out = self._pack_normalized(x, weight, residual)
        check(
            self.gate_kernel(draft=draft)(
                *pointers(*self.x, *self.w, *down.x),
                1 / down.activation_scale,
                self.weight_scale * self.activation_scale,
            )
        )
        return down._project(), out

    @staticmethod
    def _rotation(x, weights, rot, pos, cache, dtype):
        _require(x, (1, 32, 6144), (FP, BF) if dtype == BF else (FP,))
        qs, ks = weights["q_norm.weight"], weights["k_norm.weight"]
        for w in (qs, ks):
            _require(w, (128,), (dtype,))
        c, s = rot
        for a in (c, s):
            _require(a, (1, 32, 1, 128), (dtype,))
        _require(pos, (32,), (torch.long,))
        capacity = cache.keys.size(0)
        if not SPAN <= capacity <= 32768:
            raise ValueError("Unexpected KV capacity")
        for t in (cache.keys, cache.values):
            _require(t, (capacity, 8, 128), (dtype,))
        q = torch.empty((1, 32, 32, 128), device=x.device, dtype=dtype)
        return q, (x, qs, ks, c, s, pos, q, cache.keys, cache.values)

    def rotate(self, x, weights, rot, pos, cache):
        """Normalize and rotate Q/K, then cache K/V at the physical tree slots."""
        if (self.rows, self.n, self.k) != (32, 6144, 4096):
            raise ValueError("Expected a 32-slot target QKV projection")
        q, src = self._rotation(x, weights, rot, pos, cache, FP)
        if self.output_bits is None:
            self.lib.rotate_qk.argtypes = [C.c_void_p] * 10
            check(self.lib.rotate_qk(*pointers(*src)))
        else:
            _require(self.output_bits, (256, 64, 512), (torch.uint8,))
            if self.staged:
                op = self.lib.staged_rotary
            else:
                op = self.lib.preview_output
                op.argtypes = [C.c_void_p] * 11
            check(op(*pointers(*src, self.output_bits)))
        return q

    def draft_rotate(self, x, weights, rot, pos, cache):
        """Read the BF16 lookup or FP16 projection and write BF16 queries, keys and values."""
        if not self.staged_draft or (self.rows, self.k, self.n) != (32, 4096, 4096):
            raise ValueError("Expected a staged 32-row DSpine output projection")
        q, src = self._rotation(x, weights, rot, pos, cache, BF)
        _require(self.w[0], (256, 64, 512), (torch.uint8,))
        _bind_draft_tiles(self.lib)
        check(self.lib.draft_rotary(*pointers(*src, self.w[0]), int(x.dtype == BF)))
        return q

    def draft_attention(self, q, cache, pos):
        """Pack causal DSpine attention directly into the input to the output projection."""
        if not self.staged_draft or (self.rows, self.k, self.n) != (32, 4096, 4096):
            raise ValueError("Expected a staged 32-row DSpine output projection")
        _require(q, (1, 32, 32, 128), (BF,))
        _require(pos, (32,), (torch.long,))
        span = cache.keys.size(0)
        if not SPAN <= span <= 32768:
            raise ValueError("Unexpected DSpine KV capacity")
        for plane in (cache.keys, cache.values):
            _require(plane, (span, 8, 128), (BF,))
        _require(self.w[0], (256, 64, 512), (torch.uint8,))
        _bind_draft_tiles(self.lib)
        check(
            self.lib.draft_attention(
                *pointers(q, cache.keys, cache.values, pos, *self.x),
                1 / self.activation_scale,
                self.w[0].data_ptr(),
            )
        )
        return self._project()

    def match_paths(self, tree, pos):
        """Schedule row pairs and resolve partial KV tiles once per verification pass."""
        if not self.staged or not self.prefix_tiles or self.rows != 32:
            raise ValueError("Matching requires staged 32-slot prefix attention")
        _require(tree, (3, 32), (torch.long,))
        _require(pos, (32,), (torch.long,))
        _bind_matched(self.lib)
        plan = torch.empty(MATCHED_SHAPE, device=tree.device, dtype=torch.int32)
        check(self.lib.match_paths(*pointers(tree, pos, plan)))
        return plan

    def attend(self, q, cache, pos, tree, paths, *, paired=False):
        """One or two nodes per block and KV head. A null path selects contiguous causal replay."""
        if self.rows != self.verifier_rows or self.k != 4096 or self.n != 4096:
            raise ValueError("Tree attention needs the target output projection")
        _require(q, (1, self.rows, 32, 128), (FP,))
        span = cache.keys.size(0)
        if not SPAN <= span <= 32768:
            raise ValueError("Unexpected KV capacity")
        for t in (cache.keys, cache.values):
            _require(t, (span, 8, 128), (FP,))
        _require(pos, (self.rows,), (torch.long,))
        _require(tree, (3, self.rows), (torch.long,))
        matched = paths is not None and paths.shape == MATCHED_SHAPE
        if matched and not self.staged:
            raise ValueError("Matched paths require staged attention")
        if paths is not None:
            _require(paths, MATCHED_SHAPE if matched else (self.rows, 32), (torch.int32,))
        if self.prefix_tiles and not self.share_ancestors:
            raise ValueError("Full prefix tiles require ancestor sharing")
        if self.share_ancestors and (not paired or self.rows != 32):
            raise ValueError("Ancestor sharing requires the paired 32-slot verifier")
        args = (
            *pointers(q, cache.keys, cache.values, pos, tree, paths, *self.x),
            1 / self.activation_scale,
        )
        if self.staged:
            if not self.prefix_tiles:
                raise ValueError("Staged attention requires paired prefix tiles")
            _require(self.w[0], (256, 64, 512), (torch.uint8,))
            if matched:
                _bind_matched(self.lib)
                op = self.lib.matched_attention
            else:
                op = self.lib.staged_attention
            check(op(*args, self.w[0].data_ptr()))
        else:
            mode = 2 + int(self.prefix_tiles) if self.share_ancestors else int(paired)
            check(self.lib.tree_pack(*args, mode))
        return self._project()

    def gate(self, up):
        if self.k != 12288:
            raise ValueError("SwiGLU expects the down projection")
        _require(up, (1, self.rows, 2 * self.k), (FP,))
        check(
            self.lib.gate(
                *pointers(up, *self.x), self.rows, 1 / self.activation_scale, int(self.adaptive)
            )
        )
        return self._project()

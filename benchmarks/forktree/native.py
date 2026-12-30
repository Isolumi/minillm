"""Bindings for the scoped CUDA kernels and the archived 5090 cuBLASLt plans."""

import ctypes as C
import json
from pathlib import Path

import numpy as np
import torch

P, I, F = C.c_void_p, C.c_int, C.c_float
WIDTH = 32
VOCAB = 151936
CONTEXT = 1152
# Three sample-exact, faster choices from the original 5090 sweep. Fail closed on
# a different library rather than silently benchmarking another implementation.
CHOICES = {
    (24576, 4096): (5, [67, 18, 16, 1, 18, 0]),
    (4096, 12288): (4, [35, 15, 18, 2, 0, 2098079]),
    (151936, 4096): (2, [67, 15, 16, 1, 18, 0]),
}


def check(status):
    if status:
        raise RuntimeError(f"Native MiniLLM experiment returned error {status}")


def pointers(*tensors):
    yield torch.cuda.current_stream().cuda_stream
    for t in tensors:
        if t is not None and (not t.is_cuda or not t.is_contiguous()):
            raise ValueError("The native kernels require contiguous CUDA buffers")
        yield t.data_ptr() if t is not None else None


def library(path):
    lib = C.CDLL(str(Path(path).resolve()))
    lib.init_plan.argtypes = [C.POINTER(P), I, I, I, I, P, P, C.c_uint64]
    lib.describe.argtypes = [P, I, C.POINTER(I)]
    lib.project_fp8.argtypes = [P, I] + [P] * 7
    lib.destroy_plan.argtypes = [P]
    lib.destroy_plan.restype = None
    lib.fill.argtypes = [P, P, P, I, I]
    lib.plan.argtypes = [P] * 16 + [F, F, F]
    lib.remember.argtypes = [P, P, P, I]
    lib.finish.argtypes = [P] * 11 + [I] * 4
    return lib


class Products:
    def __init__(self, lib):
        self.lib = lib
        self.handles = {}
        self.workspace = torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda")
        self.one = torch.ones((), device="cuda")
        try:
            for shape, (idx, expected) in CHOICES.items():
                handle = P()
                self.handles[shape] = (handle, idx)
                size = lib.init_plan(
                    C.byref(handle),
                    WIDTH,
                    *shape,
                    False,
                    self.one.data_ptr(),
                    self.one.data_ptr(),
                    self.workspace.numel(),
                )
                if idx >= size:
                    raise RuntimeError(f"Missing cuBLASLt choice for {shape}")
                cfg = (I * 6)()
                check(lib.describe(handle, idx, cfg))
                if list(cfg) != expected:
                    raise RuntimeError(f"cuBLASLt plan changed for {shape}")
        except Exception:
            self.close()
            raise

    def target(self, x, w, s, v):
        if w.shape not in self.handles:
            return torch._scaled_mm(x, w.t(), s, v, out_dtype=torch.float16, use_fast_accum=True)[
                None
            ]
        assert x.shape == (WIDTH, w.shape[1]) and x.is_contiguous() and w.is_contiguous()
        assert x.dtype == w.dtype == torch.float8_e4m3fn and s.dtype == v.dtype == torch.float32
        assert s.numel() == v.numel() == 1
        handle, index = self.handles[w.shape]
        out = torch.empty((1, WIDTH, w.shape[0]), dtype=torch.float16, device=x.device)
        check(
            self.lib.project_fp8(
                handle,
                index,
                x.data_ptr(),
                w.data_ptr(),
                s.data_ptr(),
                v.data_ptr(),
                out.data_ptr(),
                self.workspace.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )
        )
        return out

    def close(self):
        for handle, _ in self.handles.values():
            self.lib.destroy_plan(handle)
        self.handles.clear()


def remap(vocab, source, size):
    """Match byte-level BPE pieces exactly. Special and padded rows stay unmapped."""
    indices = np.full(size, -1, dtype=np.int64)
    for text, i in source.items():
        if text in vocab:
            indices[i] = vocab[text]
    return indices


def mapped_counts(keys, trans, order):
    """Return remapped base-V keys and a mask into the original counts."""
    source_size = len(trans)
    packed = np.zeros_like(keys)
    valid = np.ones(len(keys), dtype=bool)
    for k in range(order):
        piece = trans[keys % source_size]
        packed += piece * VOCAB**k
        valid &= piece >= 0
        keys = keys // source_size
    return packed[valid], valid


def counts(lib, path, model):
    def vocab(directory):
        return json.loads((directory / "tokenizer.json").read_bytes())["model"]["vocab"]

    with np.load(path / "ngram_counts.npz", allow_pickle=False) as raw:
        size = int(raw["V"])
        trans = remap(vocab(model), vocab(path / "q35"), size)
        good = trans >= 0
        inverse = np.zeros(VOCAB, np.float32)
        prev = np.zeros(VOCAB, np.float32)
        inverse[trans[good]] = (int(raw["N"]) + size) / (raw["nxt"][good] + 1.0)
        prev[trans[good]] = raw["prev"][good]
        pairs, triples = [np.zeros((1 << 24, 2), np.int64) for _ in range(2)]
        for key, field, table, order in [
            ("keys", "cab", pairs, 2),
            ("keys3c", "n3c", pairs, 2),
            ("keys3", "c3", triples, 3),
        ]:
            ids, keep = mapped_counts(raw[key], trans, order)
            values = raw[field][keep]
            assert (
                ids.dtype == np.int64 and values.dtype == np.float32 and len(ids) < len(table) // 2
            )
            check(
                lib.fill(
                    table.ctypes.data,
                    ids.ctypes.data,
                    values.ctypes.data,
                    len(ids),
                    key == "keys3c",
                )
            )
    return [torch.from_numpy(arr).cuda() for arr in (pairs, triples, inverse, prev)]


class Search:
    def __init__(self, lib, tables, *, on=0.2, off=0.45, local=False, discount=0.0):
        self.lib = lib
        self.tables = tables
        self.on, self.off, self.discount = on, off, discount

        def empty(*shape, dtype=torch.float32):
            return torch.empty(shape, device="cuda", dtype=dtype)

        self.sums = empty(15, 149)
        self.logq = empty(15, 32)
        self.pairs = empty(15, 32, 32, 3)
        self.edges = empty(14, 1025, 32)
        self.parents = empty(32, dtype=torch.int32)
        self.limit = empty(1, dtype=torch.int32)
        self.result = empty(35, dtype=torch.int32)
        self.chain = torch.arange(-1, 31, device="cuda", dtype=torch.int32)
        self.history = empty(8194, dtype=torch.int64) if local else None

    def reset(self, prompt, first, limit):
        # Position of the final allowed output, zero based.
        self.limit.fill_(len(prompt) + limit - 1)
        if self.history is not None:
            self.history.zero_()
            seed = torch.tensor([*prompt, first], device="cuda", dtype=torch.int64)
            check(self.lib.remember(*pointers(self.history, seed), len(seed)))

    def plan(self, root, logits, tree):
        assert (
            logits.is_contiguous()
            and logits.shape == (15, VOCAB)
            and logits.dtype == torch.bfloat16
        )
        assert root.dtype == tree.dtype == torch.long and root.numel() >= 1
        assert tree.shape == (3, WIDTH)
        values, ids = logits.topk(32)
        check(
            self.lib.plan(
                *pointers(
                    *self.tables,
                    root,
                    ids,
                    values,
                    logits,
                    self.sums,
                    self.logq,
                    self.pairs,
                    self.edges,
                    tree,
                    self.parents,
                    self.history,
                ),
                self.on,
                self.off,
                self.discount,
            )
        )

    def linear(self, n):
        assert 0 < n < WIDTH
        self.parents.copy_(self.chain)
        self.parents[n + 1 :].fill_(-1)

    def commit(self, tree, choices, pos, lengths, root, cache, eos):
        assert choices.dtype == tree.dtype == pos.dtype == root.dtype == torch.int64
        assert tree.shape == (3, WIDTH) and choices.shape == pos.shape == (WIDTH,)
        assert lengths.shape == (2,) and root.numel() >= 1 and len(eos) == 2
        assert cache.is_contiguous() and cache.ndim == 3 and cache.shape[::2] == (82, 1024)
        assert CONTEXT + WIDTH <= cache.size(1) <= 32768
        # The optional per-request n-gram table in search.cu is sized for the default.
        if self.history is not None and cache.size(1) > CONTEXT + WIDTH:
            raise ValueError("Local n-gram tracking requires the default context")
        assert cache.dtype == torch.int16 and lengths.dtype == torch.int32
        check(
            self.lib.finish(
                *pointers(
                    tree,
                    self.parents,
                    choices,
                    pos,
                    lengths,
                    root,
                    self.limit,
                    self.result,
                    cache,
                    self.history,
                ),
                cache.shape[0],
                cache.shape[1],
                *eos,
            )
        )

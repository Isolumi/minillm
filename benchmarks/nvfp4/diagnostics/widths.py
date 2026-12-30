"""Time the Qwen verifier at several row counts with the same committed prefix.

Keep all existing rows and ancestor lists fixed as more siblings are added.
Include the target head and computation of future draft features. Exclude
tree construction, the path walk, cache compaction and host readback.
"""

import copy
import ctypes as C
import hashlib
import json
import random
import statistics
from functools import partial
from types import SimpleNamespace

import torch

from benchmarks.forktree.data import cases

from ..benchmark import configure, parser, prepare_engine
from ..engine import Block, Engine
from ..matrix import _storage

WIDTHS = (16, 32, 48, 64)
LENGTHS = (32, 128, 256, 512, 896)


class Probe(Engine):
    device_search = False

    def _paths(self):
        return self.paths

    def _shortlist_input(self, last, features):
        projected = super()._shortlist_input(last, features)
        if torch.cuda.is_current_stream_capturing():
            self.projected = projected
        return projected

    def _score(self, last):
        # Prefill uses the same head on a repeated last prompt vector.
        # Keep a reference to the decode graph's persistent output only.
        if torch.cuda.is_current_stream_capturing():
            self.vectors = last
        return super()._score(last)


def bind(work, standard, rows):
    if rows not in WIDTHS:
        raise ValueError("Only 16, 32, 48 and 64 rows are implemented")
    handle = C.CDLL(str((work / "rows.so").resolve()))
    handle.linear_rows.argtypes = standard.project.argtypes
    handle.gate_rows.argtypes = [C.c_int, *standard.gate_up.argtypes]
    handle.tree_rows.argtypes = [C.c_int, *standard.tree_pack.argtypes]
    return SimpleNamespace(
        rms=standard.rms,
        quantize=standard.quantize,
        gate_up=partial(handle.gate_rows, rows),
        tree_pack=partial(handle.tree_rows, rows),
        linear=handle.linear_rows,
    )


def resize(p, work, rows, *, cls=None):
    cls = cls or type(p)
    q = cls.__new__(cls)
    q.__dict__.update(vars(p))
    lib = bind(work, p.head4.lib, rows)

    def extend(matrix):
        if matrix.rows != 32 or matrix.scale_bits != 8:
            raise ValueError("Expected the unmodified target projection")
        t = copy.copy(matrix)
        t.rows = t.padded = t.verifier_rows = rows
        t.x = _storage(rows, t.k)
        t.lib = lib
        t._multiply = lib.linear
        return t

    q.target_blocks = [
        Block(extend(b.qkv), extend(b.out), extend(b.gate_up), extend(b.down))
        for b in p.target_blocks
    ]
    f, h, tag = p.basis
    q.basis = f, extend(h), tag
    q.feature4 = extend(p.feature4)
    q.context4 = extend(p.context4)
    q.pos = torch.arange(rows, device="cuda")
    q.tree = torch.zeros((3, rows), device="cuda", dtype=torch.long)
    q.paths = torch.zeros((rows, 32), device="cuda", dtype=torch.int32)
    return q


def layout(n):
    if n not in WIDTHS:
        raise ValueError("Unexpected probe width")
    # A trunk with depth 15 then siblings branching off those same ancestors.
    return [list(range(i if i < 16 else (i - 16) % 15 + 1)) + [i] for i in range(n)]


def assign(q, length, ids):
    n = len(q.pos)
    q.pos.copy_(torch.arange(length, length + n, device="cuda"))
    q.tree[0].copy_(torch.tensor(ids[:n], device="cuda"))
    for i, path in enumerate(layout(n)):
        q.tree[1, i] = len(path) - 1
        q.paths[i, : len(path)] = torch.tensor(path, device="cuda", dtype=torch.int32)


def time_graph(g):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(8):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / 8


def check(engines, graphs, prefix):
    reference = None
    for k in [64, *engines]:
        q = engines[k]
        graphs[k].replay()
        n = len(q.pos)
        values = (
            q.vectors,
            q.projected,
            q.choices,
            q.cache[:, prefix : prefix + n].transpose(0, 1),
        )
        if reference is None:
            if not torch.isfinite(q.vectors).all():
                raise ValueError("Non-finite verifier result")
            reference = tuple(t.clone() for t in values)
        else:
            for name, t, u in zip(
                ("hidden states", "shortlist inputs", "token IDs", "cache"),
                values,
                reference,
                strict=True,
            ):
                if not torch.equal(t, u[:n]):
                    raise ValueError(f"Width {k} differs on {name} at {prefix}")


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rng = random.Random(5090)
    args.policies = ["quick4"]
    data = cases(args.fork, args.model)["dev_math"]
    pool = [x for r in data[:15] for x in r["prompt"]]
    if len(pool) < max(LENGTHS) + max(WIDTHS):
        raise ValueError("Not enough input tokens")
    result = {
        "rows_sha": hashlib.sha256((args.work / "rows.so").read_bytes()).hexdigest(),
        "scope": "target, output selection and draft context only",
        "samples": {},
    }
    p, _ = prepare_engine(args, engine=Probe)
    try:
        configure(p, "quick4")
        p.device_search = False
        p.paths = torch.zeros((32, 32), device="cuda", dtype=torch.int32)
        p.prefill(pool[:128])
        engines = {"original": p, **{k: resize(p, args.work, k) for k in WIDTHS}}
        graphs = {}
        for label, q in engines.items():
            assign(q, 128, pool[128:192])
            for _ in range(3):
                q._verify()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                q._verify()
            graphs[label] = g
        order = list(engines)
        for length in LENGTHS:
            p.prefill(pool[:length])
            for q in engines.values():
                assign(q, length, pool[length : length + 64])
            check(engines, graphs, length)
            samples = {name: [] for name in order}
            for _ in range(21):
                rng.shuffle(order)
                for k in order:
                    samples[k].append(time_graph(graphs[k]))
            check(engines, graphs, length)
            medians = {k: statistics.median(t[1:]) for k, t in samples.items()}
            quartiles = {k: statistics.quantiles(t[1:], n=4) for k, t in samples.items()}
            print(length, {k: round(v, 4) for k, v in medians.items()})
            result["samples"][length] = {"median_ms": medians, "quartiles_ms": quartiles}
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        p.close()


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)

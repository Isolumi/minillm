"""Preselect cuBLASLt prompt products that agree with scoped FP8 control probes."""

import ctypes as C

import torch

from benchmarks.forktree.native import I, P, check

FIRST, LAST, LONGEST = 80, 192, 1151

# Inclusive row ranges and tile IDs from the longer prompt sweep. Leave
# gaps on the default kernel, including the regression at 225–256 rows.
LONG_TILES = {
    (6144, 4096): (
        (193, 224, 18),
        (257, 320, 18),
        (449, 896, 20),
        (897, 960, 18),
        (961, 1024, 20),
        (1057, LONGEST, 20),
    ),
    (4096, 4096): ((321, 448, 18), (641, LONGEST, 20)),
    (24576, 4096): (
        (193, 224, 20),
        (257, 384, 20),
        (449, 576, 20),
        (641, 768, 20),
        (897, 960, 20),
        (1025, 1088, 20),
    ),
    (4096, 12288): (
        (193, 224, 15),
        (449, 512, 19),
        (609, 640, 18),
        (641, LONGEST, 20),
    ),
}


def tile(rows, n, k):
    """Winners of the 5090 prefill sweep. Unknown lengths take the normal path."""
    if FIRST <= rows <= LAST:
        if (n, k) == (6144, 4096) and 88 <= rows <= 128:
            return 15
        if (n, k) == (4096, 4096):
            return 15
        if (n, k) == (24576, 4096) and rows >= 101:
            return 20 if rows <= 128 else 18
        if (n, k) == (4096, 12288) and rows >= 129:
            return 15
    if rows > LAST:
        for start, stop, candidate in LONG_TILES.get((n, k), ()):
            if start <= rows <= stop:
                return candidate
    return None


class _Plans:
    def __init__(self, products):
        self.lib = products.lib
        self.lib.init_prefill.argtypes = [C.POINTER(P), I, I, I, P, P, C.c_uint64]
        self.handles = {}
        self.products = products

    def prepare(self, rows, block, candidate, rng=None, *, sample=None):
        n, k = block.weight.shape
        handle = P()
        p = self.products
        keep = False
        try:
            count = self.lib.init_prefill(
                C.byref(handle),
                rows,
                n,
                k,
                p.one.data_ptr(),
                block.scale.data_ptr(),
                p.workspace.numel(),
            )
            if count < 0:
                check(count)
            cfg = (I * 6)()
            for i in range(count):
                check(self.lib.describe(handle, i, cfg))
                # Pin the algorithm, MMA tile and absence of split-K.
                if cfg[0] != 67 or cfg[1] != candidate or cfg[3] != 1:
                    continue
                if sample is None:
                    q = torch.randn((rows, k), device="cuda", generator=rng)
                    q = (q * 50).clamp_(-448, 448).to(torch.float8_e4m3fn)
                else:
                    if tuple(cfg[:5]) != (67, 20, 15, 1, 18):
                        continue
                    q = sample
                test = self._call(handle, i, q, block)
                ref = torch._scaled_mm(
                    q,
                    block.weight.t(),
                    p.one,
                    block.scale,
                    out_dtype=torch.float32,
                    use_fast_accum=True,
                )
                if torch.equal(test, ref):
                    self.handles[rows, n, k] = (handle, i)
                    keep = True
                return ref
        finally:
            if handle and not keep:
                self.lib.destroy_plan(handle)

    def _call(self, handle, index, x, layer):
        p = self.products
        out = torch.empty((len(x), len(layer.weight)), device=x.device, dtype=torch.float32)
        check(
            self.lib.project_fp8(
                handle,
                index,
                x.data_ptr(),
                layer.weight.data_ptr(),
                p.one.data_ptr(),
                layer.scale.data_ptr(),
                out.data_ptr(),
                p.workspace.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )
        )
        return out

    def project(self, x, layer):
        plan = self.handles.get((len(x), *layer.weight.shape))
        if plan is None:
            return None
        return self._call(*plan, x, layer)

    def close(self):
        for handle, _ in self.handles.values():
            self.lib.destroy_plan(handle)
        self.handles.clear()


class Plans(_Plans):
    """Keep the existing output precision, row scales and layer rounding points.

    Each chosen tile must match the reference product for this exact prompt
    length on a generated input, before timing. This is a regression check,
    not a proof for every input. Also verify complete requests and caches.
    """

    def __init__(self, products, layer, *, last=LAST):
        super().__init__(products)
        rng = torch.Generator(device="cuda").manual_seed(5090)
        try:
            for rows in range(FIRST, last + 1):
                for block in (layer.qkv, layer.out, layer.gate_up, layer.down):
                    n, k = block.weight.shape
                    candidate = tile(rows, n, k)
                    if candidate is not None:
                        self.prepare(rows, block, candidate, rng)
        except Exception:
            self.close()
            raise


class LongPlans(_Plans):
    """Use at most four descriptors for one long request.

    Check the first real product of each shape against the regular FP8 path.
    Keep its reference output. The measured tile is only reused on subsequent
    layers if the two float32 products agreed exactly.
    """

    def __init__(self, products):
        super().__init__(products)
        self.checked = set()

    def project(self, x, layer):
        if len(x) <= LONGEST:  # The final layer can have just one row.
            return None
        key = len(x), *layer.weight.shape
        if key not in self.checked:
            self.checked.add(key)
            return self.prepare(len(x), layer, 20, sample=x)
        return super().project(x, layer)

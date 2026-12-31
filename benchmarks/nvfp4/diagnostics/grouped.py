"""Share long prefix reads across pairs while keeping the four original softmax stripes."""

import ctypes as C

import torch


class Grouped:
    """Replace both paired attention entry points for a single stream."""

    def __init__(self, work, standard, *, prefetch=False):
        self.standard = standard
        handle = C.CDLL(str((work / "rows.so").resolve()))
        self.pack = handle.prefetched_pack if prefetch else handle.grouped_pack
        self.pack.argtypes = [*standard.tree_pack.argtypes[:-1], C.c_void_p]
        # 16 node pairs x 8 KV heads x 4 stripes. Each Part in rows.cu
        # holds 256 float4 accumulators and four stats, padded to 128 B.
        self.scratch = torch.empty((16, 8, 4, 264, 4), device="cuda", dtype=torch.float32)

    def tree_pack(self, *args):
        if args[-1] != 3:
            raise ValueError("Grouped attention needs the 32-slot paired prefix kernel")
        return self.pack(*args[:-1], self.scratch.data_ptr())

    def staged_attention(self, *args):
        # This entry point ends with the output-weight prefetch pointer.
        # Grouped attention needs the same inputs and a reduction buffer.
        return self.pack(*args[:-1], self.scratch.data_ptr())

    def __getattr__(self, key):
        return getattr(self.standard, key)

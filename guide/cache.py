"""05 · Reuse a per-layer prefix and check it against full recomputation."""
import torch

from guide.attention import check, sample
from minillm.attention import HEAD, KV_HEADS, attend, reference_attention
from minillm.kv_cache import ContiguousKVCache


@torch.inference_mode()
def main():
    q, k, v, pos, _ = sample()
    cache = ContiguousKVCache(21, KV_HEADS, HEAD, device=k.device, dtype=k.dtype)
    full = reference_attention(q, k, v, pos, pos)
    for start, end in [(0, 20), (20, 21)]:
        rows = slice(start, end)
        result = attend(q[:, rows], k[:, rows], v[:, rows], cache)
        keys, values = cache.read_prefix()
        assert cache.length == end
        torch.testing.assert_close(keys, k[:, :end], rtol=0, atol=0)
        torch.testing.assert_close(values, v[:, :end], rtol=0, atol=0)
        check(f"{end} live positions", result, full[:, rows])
        print("Live bytes per layer", keys.nbytes + values.nbytes)
    try:
        cache.append(k[0, :1], v[0, :1])
    except ValueError:
        assert cache.length == 21
    else:
        raise AssertionError("Accepted a write past capacity")
    cache.reset()
    assert cache.length == 0
    check("Reuse slot 0", attend(q[:, :1], k[:, :1], v[:, :1], cache), full[:, :1])
    print("Overflow and reset passed")


if __name__ == "__main__":
    main()

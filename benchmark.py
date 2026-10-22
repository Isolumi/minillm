import statistics

import torch
import torch.nn.functional as F

from minillm.attention import reference_attention
from minillm.kv_cache import ContiguousKVCache


def measure_us(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(50):
            fn()
        end.record()
        end.synchronize()

        samples.append(start.elapsed_time(end) * 1000 / 50)

    return statistics.median(samples), min(samples), max(samples)


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("need CUDA")

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float16
    query_heads, kv_heads, head_dim = 32, 32, 64

    print("tokens  KV_MiB  median_us  min_us  max_us")

    for length in (128, 512, 2048, 8192):
        cache = ContiguousKVCache(
            length, kv_heads, head_dim, device=device, dtype=dtype
        )
        cache.append(
            torch.randn(length, kv_heads, head_dim, device=device, dtype=dtype),
            torch.randn(length, kv_heads, head_dim, device=device, dtype=dtype),
        )
        k, v = cache.read_prefix()

        q = torch.randn(1, 1, query_heads, head_dim, device=device, dtype=dtype)
        query_positions = torch.tensor([length - 1], device=device)
        key_positions = torch.arange(length, device=device)

        def decode():
            return reference_attention(q, k, v, query_positions, key_positions)

        expected = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        ).transpose(1, 2)
        torch.testing.assert_close(decode(), expected, rtol=1e-4, atol=1e-4)

        median, minimum, maximum = measure_us(decode)
        mib = (cache.keys.nbytes + cache.values.nbytes) / 1024**2

        print(f"{length:6d}  {mib:6.2f}  {median:9.2f}  {minimum:6.2f}  {maximum:6.2f}")


if __name__ == "__main__":
    main()

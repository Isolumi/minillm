"""Isolate a decode operation. Section 07 uses guide.baseline for full requests."""
import argparse
import statistics

import torch
import torch.nn.functional as F

from minillm.attention import apply_rope, cached_attention, reference_attention, sdpa
from minillm.kv_cache import ContiguousKVCache
from minillm.kernels.triton.attention import triton_decode_attention


def measure_us(functions):
    for fn in functions.values():
        for _ in range(10):
            fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()

    samples = {name: [] for name in functions}
    names = list(functions)

    for trial in range(5):
        order = names if trial % 2 == 0 else names[::-1]

        for name in order:
            fn = functions[name]
            start.record()
            for _ in range(50):
                fn()
            end.record()
            end.synchronize()

            samples[name].append(start.elapsed_time(end) * 1000 / 50)

    return {
        name: (statistics.median(values), min(values), max(values))
        for name, values in samples.items()
    }


def check_cached_path(device, dtype):
    q = torch.randn(1, 9, 4, 16, device=device, dtype=dtype)
    k = torch.randn(1, 9, 2, 16, device=device, dtype=dtype)
    v = torch.randn_like(k)
    positions = torch.arange(9, device=device)
    theta = 10000.0

    expected = reference_attention(
        apply_rope(q, positions, theta),
        apply_rope(k, positions, theta),
        v,
        positions,
        positions,
    )

    cache = ContiguousKVCache(9, 2, 16, device=device, dtype=dtype)
    parts = [
        cached_attention(q[:, :3], k[:, :3], v[:, :3], cache, theta)
    ]

    for i in range(3, 9):
        parts.append(
            cached_attention(
                q[:, i:i+1],
                k[:, i:i+1],
                v[:, i:i+1],
                cache,
                theta,
            )
        )

    torch.testing.assert_close(
        torch.cat(parts, dim=1), expected, rtol=1e-4, atol=1e-4
    )
    print("Cached prefill + Triton decode passed")


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("need CUDA")

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float16
    parser = argparse.ArgumentParser()
    parser.add_argument("--head-dim", choices=[64, 128], type=int, default=128)
    head_dim = parser.parse_args().head_dim
    query_heads = 32
    print(f"FP16 inputs, {query_heads} query heads, {head_dim} features per head")
    print("Qwen3-8B uses 8 KV heads and 128 features. Other shapes are synthetic.")

    check_cached_path(device, dtype)

    print("Hkv tokens KV_MiB backend   median_us min_us max_us")

    for kv_heads in (8, 32):
        for length in (1, 63, 64, 65, 129, 1024, 2048, 8192):
            cache = ContiguousKVCache(
                length, kv_heads, head_dim, device=device, dtype=dtype
            )
            cache.append(
                torch.randn(
                    length, kv_heads, head_dim, device=device, dtype=dtype
                ),
                torch.randn(
                    length, kv_heads, head_dim, device=device, dtype=dtype
                ),
            )
            k, v = cache.read_prefix()

            q = torch.randn(
                1, 1, query_heads, head_dim, device=device, dtype=dtype
            )
            query_positions = torch.tensor([length - 1], device=device)
            key_positions = torch.arange(length, device=device)

            functions = {
                "reference": lambda: reference_attention(
                    q, k, v, query_positions, key_positions
                ),
                "sdpa": lambda: sdpa(q, k, v),
                "triton": lambda: triton_decode_attention(q, k, v),
            }

            expected = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(),
                k.transpose(1, 2).float(),
                v.transpose(1, 2).float(),
                is_causal=False,
                enable_gqa=True,
            ).transpose(1, 2)

            for name, fn in functions.items():
                # SDPA returns FP16. The reference and experimental kernel return FP32.
                tolerance = 0.002 if name == "sdpa" else 1e-4
                torch.testing.assert_close(
                    fn().float(), expected, rtol=tolerance, atol=tolerance
                )

            mib = (cache.keys.nbytes + cache.values.nbytes) / 1024**2

            for name, (median, minimum, maximum) in measure_us(functions).items():
                print(
                    f"{kv_heads:3d} {length:6d} {mib:6.2f} {name:9s} "
                    f"{median:9.2f} {minimum:6.2f} {maximum:6.2f}"
                )


if __name__ == "__main__":
    main()

import torch


class ContiguousKVCache:
    def __init__(
        self,
        capacity: int,
        kv_heads: int,
        head_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ):
        if capacity < 1:
            raise ValueError("capacity must be positive")

        shape = (capacity, kv_heads, head_dim)
        self.keys = torch.empty(shape, device=device, dtype=dtype)
        self.values = torch.empty(shape, device=device, dtype=dtype)
        self.length = 0

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        # k/v: [new_tokens, kv_heads, head_dim]
        if k.ndim != 3 or k.shape != v.shape or k.shape[1:] != self.keys.shape[1:]:
            raise ValueError("expected K/V shape [tokens, kv_heads, head_dim]")

        if (
            k.device != self.keys.device
            or v.device != self.values.device
            or k.dtype != self.keys.dtype
            or v.dtype != self.values.dtype
        ):
            raise ValueError("K/V device and dtype must match the cache")

        end = self.length + k.shape[0]
        if end > self.keys.shape[0]:
            raise ValueError("KV cache full :(")

        self.keys[self.length:end].copy_(k)
        self.values[self.length:end].copy_(v)
        self.length = end

    def read_prefix(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.keys[:self.length].unsqueeze(0),
            self.values[:self.length].unsqueeze(0),
        )

    def reset(self) -> None:
        self.length = 0

"""Compatibility import for the original standalone decode experiment."""
from minillm.kernels.triton.attention import triton_decode_attention

__all__ = ["triton_decode_attention"]

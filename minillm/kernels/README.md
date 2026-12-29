# Kernel experiments

Use `triton/` for Triton, `cuda/` for CUDA C++ and `cutlass/` for CUTLASS or CuTe.
Only the experimental Triton decode kernel currently exists. The Qwen3 runner uses
PyTorch SDPA. Run `python benchmark.py` to compare decode kernels independently.
Keep implementations here until correctness and full-request measurements justify
selecting one in the engine.

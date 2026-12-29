# MiniLLM · Building and optimizing the engine

Run these commands from the extracted project root on Linux with uv. The first two checks use synthetic FP16 tensors. Sections 06–08 use an RTX 5090. Allow about 16.4 GB for the checkpoint in addition to the Python environments.

## 04 and 05 · Attention and cache

```bash
uv sync --frozen
.venv/bin/python -m guide.attention
.venv/bin/python -m guide.cache
```

## 06 · Run the model and compare against Transformers

```bash
.venv/bin/hf download Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --include '*.json' --include '*.safetensors' --include '*.txt' \
  --local-dir models/qwen3-8b
MINILLM_RMSNORM=eager .venv/bin/python -m guide.runner
MINILLM_RMSNORM=eager .venv/bin/python -m guide.verify
```

## 07 · Matched generation

Select the original eager RMSNorm for both verification and timing. Keep the two processes separate. Let one exit before starting the other. The guide uses Python 3.14 for MiniLLM and 3.12 for vLLM. The download includes the original dependency list for the vLLM environment under `benchmarks/baseline/`.

```bash
uv venv --no-project --managed-python --python 3.12 .venv/vllm
uv pip install --python .venv/vllm/bin/python vllm==0.33.0
.venv/bin/python -m guide.request
MINILLM_RMSNORM=eager .venv/bin/python -m guide.verify --baseline
MINILLM_RMSNORM=eager .venv/bin/python -m guide.baseline minillm
.venv/vllm/bin/python -m guide.baseline vllm
.venv/bin/python -m guide.baseline compare
```

The frozen Section 07 request, verification and timings live in `benchmarks/baseline/`. The charts use these original measurements. Run `.venv/bin/python -m guide.baseline compare --recorded` to inspect them at any time.

`guide.request` reconstructs the schedule and checks the frozen prompt. Each `guide.verify --baseline` creates a timestamped directory under `benchmarks/runs/`. Both timing commands write once to the latest verified directory. To repeat the comparison, start with a fresh verification. Each engine gets five warmups and 30 measured calls. Compare elapsed time from prompt IDs to returned IDs. The engines use different instrumentation for first-token and inter-token measurements.

## 08 · Fuse RMSNorm in Triton

The 5090 now defaults to Triton. Compare it with eager PyTorch on the six synthetic shapes and then with the checkpoint from Section 06. The runner checks logits, greedy IDs and all 36 KV prefixes before alternating the two implementations. Use fresh output paths for each run.

```bash
.venv/bin/python -m pytest -q tests/test_rmsnorm.py
.venv/bin/python -m guide.rmsnorm kernels --output benchmarks/runs/kernels.json
.venv/bin/python -m guide.rmsnorm runner --output benchmarks/runs/runner.json
```

To repeat the five-way experiment, load FlashInfer in a temporary uv environment. Only implementations that pass the model checks enter the request timings.

```bash
for mode in kernels runner; do
  uv run --no-sync --with flashinfer-python==0.7.2.post1 python -m guide.rmsnorm \
    "$mode" --output "benchmarks/runs/full-$mode.json" \
    --backends eager native compiled flashinfer triton
done
```

For the separate vLLM comparison, repeat Section 07 from verification onward with `MINILLM_RMSNORM=triton` on both MiniLLM commands. The recorded data in `benchmarks/rmsnorm/` includes the kernel sweep, paired trials and both single-engine runs.

## Inspect the shared engine

The API and these examples call the same runner. The API uses a configurable 4,096-token default. The benchmark fixes capacity at 1,152. Run the following separately from timed comparisons.

```bash
.venv/bin/python -m guide.profile prefill
.venv/bin/python -m guide.profile decode --trace decode.json
.venv/bin/python benchmark.py
```

The profiler covers one warmed prefill or eight decode calls including greedy selection. The kernel benchmark isolates attention with synthetic FP16 inputs. Its Qwen3 configuration uses 32 query heads, eight KV heads and 128 features per head. Use `--head-dim 64` for the earlier synthetic widths.

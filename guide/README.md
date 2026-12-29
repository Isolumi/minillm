# MiniLLM · Building the engine

Run these commands from the extracted project root on Linux with uv. The first two checks use synthetic FP16 tensors. The final two chapters need an RTX 5090 and roughly 16.4 GB of disk space for the checkpoint, plus the Python environments.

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
.venv/bin/python -m guide.runner
.venv/bin/python -m guide.verify
```

## 07 · Matched generation

Keep the two processes separate. Let one exit before starting the other. The guide uses Python 3.14 for MiniLLM and 3.12 for vLLM. The download includes the original dependency list for the vLLM environment under `benchmarks/baseline/`.

```bash
uv venv --no-project --managed-python --python 3.12 .venv/vllm
uv pip install --python .venv/vllm/bin/python vllm==0.33.0
.venv/bin/python -m guide.request
.venv/bin/python -m guide.verify --baseline
.venv/bin/python -m guide.baseline minillm
.venv/vllm/bin/python -m guide.baseline vllm
.venv/bin/python -m guide.baseline compare
```

The frozen Section 07 request, verification and timings live in `benchmarks/baseline/`. The charts use these original measurements. Run `.venv/bin/python -m guide.baseline compare --recorded` to inspect them at any time.

`guide.request` reconstructs the schedule and checks the frozen prompt. Each `guide.verify --baseline` creates a timestamped directory under `benchmarks/runs/`. Both timing commands write once to the latest verified directory. To repeat the comparison, start with a fresh verification. Each engine gets five warmups and 30 measured calls. Compare elapsed time from prompt IDs to returned IDs. The engines use different instrumentation for first-token and inter-token measurements.

## Inspect the shared engine

The API and these examples call the same runner. The API uses a configurable 4,096-token default. The benchmark fixes capacity at 1,152. Run the following separately from timed comparisons.

```bash
.venv/bin/python -m guide.profile prefill
.venv/bin/python -m guide.profile decode --trace decode.json
.venv/bin/python benchmark.py
```

The profiler covers one warmed prefill or eight decode calls including greedy selection. The kernel benchmark isolates attention with synthetic FP16 inputs. Its Qwen3 configuration uses 32 query heads, eight KV heads and 128 features per head. Use `--head-dim 64` for the earlier synthetic widths.

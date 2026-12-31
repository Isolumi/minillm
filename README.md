# MiniLLM

MiniLLM runs Qwen3-8B on a single RTX 5090. The default HTTP API, [runnable guide examples](guide/README.md) and generation benchmark share one [greedy runner](minillm/runner.py) and [model implementation](minillm/model.py). The default engine uses FP16, PyTorch scaled dot-product attention and a contiguous KV cache per layer. Transformers loads the checkpoint and provides the independent verification pass.

See the [guide overview](docs/00-inference-guide.md) for the optimization roadmap.

## Run

From the repository root on Linux with uv and a CUDA GPU, install the environment and download the pinned checkpoint once.

```bash
uv sync --frozen
.venv/bin/hf download Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --include '*.json' --include '*.safetensors' --include '*.txt' \
  --local-dir models/qwen3-8b
.venv/bin/python main.py
```

The server listens at `http://127.0.0.1:8123`. Qwen’s chat template runs with thinking disabled. Stop the server before benchmarking so only one model occupies the GPU.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `MINILLM_MODEL_PATH` | `models/qwen3-8b` | Local checkpoint directory |
| `MINILLM_MODEL_NAME` | Directory name | Model ID accepted by the API |
| `MINILLM_CONTEXT_LENGTH` | 4,096 for FP16, 1,152 for NVFP4 | Combined prompt and output budget. The FP16 default reserves 576 MiB of KV buffers. The NVFP4 backend supports up to 8,320 tokens. |
| `MINILLM_RMSNORM` | `triton` on SM120, `eager` elsewhere | Choose the normalization kernel for the MiniLLM runner. |
| `MINILLM_BACKEND` | `minillm` | Select `transformers` for a compatible causal LM or a reference run. Select `nvfp4` for the experimental RTX 5090 server below. |

For the previous SmolLM2 setup, run `MINILLM_BACKEND=transformers MINILLM_MODEL_PATH=models/smollm2-1.7b-instruct .venv/bin/python main.py`.

### Experimental RTX 5090 server

After installing the environment and downloading the checkpoint above, stop the FP16 server. On Linux with CUDA 13 and `nvcc`, run the one-time [setup script](scripts/prepare_5090.sh) on an idle RTX 5090.

```bash
bash scripts/prepare_5090.sh
MINILLM_BACKEND=nvfp4 .venv/bin/python main.py
```

This serves the same `prompt_tiles4` decoder as the [batch-one benchmark](benchmarks/nvfp4/). DSpine proposes tokens and Qwen verifies a tree of 32 positions per pass. The server handles one request at a time. Set `MINILLM_CONTEXT_LENGTH=8320` for [longer prompts](benchmarks/nvfp4/REPRODUCE.md#serve-longer-prompts).

The [frozen comparison](benchmarks/nvfp4/README.md) timed this decoder and two three-bit MLP variants against eight other runtimes. See the [speed and quality results](benchmarks/quality5090/README.md) before choosing a precision.

To try the [fixed three-bit MLP](benchmarks/nvfp4/diagnostics/three.md#what-if-every-group-uses-one-table), stop the server and run the extra fit once.

```bash
bash scripts/prepare_5090.sh fixed
MINILLM_BACKEND=nvfp4 MINILLM_NVFP4_MLP=fixed3 .venv/bin/python main.py
```

For the dual-table fit, use `bash scripts/prepare_5090.sh dual` and set `MINILLM_NVFP4_MLP=dual3` in the launch command. All three accelerated paths can change Qwen's replies. Use the default backend for the FP16 reference. See the [reproduction notes](benchmarks/nvfp4/REPRODUCE.md#prepare-a-local-server) for build stages, alternate fits and timing checks.

## Verify and measure

The batch-one [DFlash](benchmarks/forktree/) and [DSpark with PCTree](benchmarks/pctree/) experiments compare speculative decoding strategies on a separate 32-slot FP8 verifier. Each includes benchmark commands and exact output checks.

On the RTX 5090 the runner uses [Triton RMSNorm](minillm/kernels/triton/rmsnorm.py) by default. Set `MINILLM_RMSNORM=eager` for the Section 07 implementation. The [Section 08 results](benchmarks/rmsnorm/) include the kernel sweep, paired generation trials and a fresh vLLM comparison.

Run `.venv/bin/python -m pytest -q` for tests, including GPU checks when CUDA is available. [Guide commands](guide/README.md) cover the GPU checks, profiling and matched MiniLLM/vLLM timing. The [Section 07 results](benchmarks/baseline/) use 1,024 input IDs and 128 outputs. To inspect them without a GPU, run `.venv/bin/python -m guide.baseline compare --recorded`.

## Responses API

```bash
curl http://127.0.0.1:8123/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","input":"Hello!","max_output_tokens":64}'
```

The same endpoint can be called with an OpenAI client by setting its base URL to `http://127.0.0.1:8123/v1` and providing any nonempty API key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8123/v1", api_key="unused")
first = client.responses.create(
    model="qwen3-8b",
    input="My name is Avery.",
    max_output_tokens=64,
)
print(first.output_text)

second = client.responses.create(
    model="qwen3-8b",
    previous_response_id=first.id,
    input="What is my name?",
    max_output_tokens=64,
)
print(second.output_text)
```

The endpoint accepts a text `input` or an array of simple `{role, content}` messages. For follow-up turns, use `previous_response_id` or send the full message history. `instructions` provides a system message for the current request. Resend it on follow-ups if needed. `store` defaults to `true`. Setting `store: false` prevents later retrieval or continuation by that response ID. The server keeps at most 128 responses in memory, evicts the oldest, and loses them on restart. Each generation starts with an empty logical KV cache. Stored history is tokenized again on the next turn.

This text-only subset supports greedy output, `max_output_tokens` (default 128, maximum 1024), `temperature=0`, and `stream=false`. Unsupported request fields are rejected. Streaming, sampling, tools, and multimodal content are planned for later milestones.

`GET /v1/responses/{response_id}` retrieves a stored response. `GET /v1/models` lists the served model, and `GET /health` reports server readiness.

# 00 · MiniLLM Inference Guide

How fast can we serve **[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) on one RTX 5090**? We'll build MiniLLM, our inference engine, compare it with vLLM, then measure what each optimization changes for the person waiting for an answer.

The guide assumes familiarity with Python, PyTorch and basic machine learning. We'll introduce GPU concepts when they explain an implementation choice. Sections **01–20** focus on the single-GPU engine. **21–24** extend it to other architectures, inputs and hardware.

## Why Qwen3-8B?

A dense text model lets us follow the same request from a PyTorch reference through custom kernels, batching and quantization. Its grouped-query attention gives us a real cache-sharing example. Four query heads share each pair of key and value heads. The [checkpoint tensors](https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json) occupy about 15.3 GiB at 16 bits, leaving room on the 5090 to experiment with cache capacity and concurrency.

## How we'll know we're making progress

| Question | Comparison |
| --- | --- |
| Is it correct? | Check individual operations against PyTorch and the complete model against Hugging Face Transformers running the same checkpoint. |
| How fast is our engine? | **vLLM** is the primary external baseline. Compare both engines for the first time in 07 and revisit the gap in 20. |
| Did this optimization help? | Compare MiniLLM before and after one change. Measure the whole request again once the change is integrated. |

## The reference request

Formal benchmarking starts in **07**, once the engine can generate a correct answer. Earlier sections use whichever examples make the mechanics clear.

| Benchmark setting | Default from 07 onward |
| --- | --- |
| Hardware | One NVIDIA GeForce RTX 5090, one engine at a time |
| Model | `Qwen/Qwen3-8B`, same revision and tokenizer in both engines |
| Precision | FP16 weights and KV cache, with any precision changes reported separately |
| Generation | Thinking disabled in the chat template, greedy decoding for repeatability |
| Workload | One request, 1,024 tokens after formatting, 128 output tokens |
| Initial state | Model resident and warmed up, empty request cache, no prefix reuse |

## Guide plan

The [writing guide](writing-the-guide.md) records the teaching approach and benchmark protocol. Existing drafts follow an earlier outline.

### Part I · Understanding inference

| # | Section | Focus |
| --- | --- | --- |
| 01 | The inference pipeline, from request to response | Trace a short prompt through prefill and one decode pass. Show when each chosen token enters the cache. |
| 02 | Measuring inference performance and identifying bottlenecks | Use a request timeline to distinguish first-token latency, time between tokens, total latency and aggregate throughput. |
| 03 | GPU fundamentals for inference on the RTX 5090 | Use the model's weight size and a single decode step to reason about memory bandwidth, compute and launch overhead. |

### Part II · Building the engine

| # | Section | Focus |
| --- | --- | --- |
| 04 | Reference attention for prefill and decode, RoPE, MHA and GQA | Follow Qwen3's per-head Q/K normalization, RoPE and grouped heads. Check the result against PyTorch with explicit causal positions. |
| 05 | Implementing the KV cache | Compare full-prefix recomputation with a contiguous cache. Verify the outputs agree and calculate the bytes each new token adds. |
| 06 | Model execution, weight loading and the generation loop | Run the same checkpoint through Hugging Face and MiniLLM. Locate the first difference in layer outputs, logits or greedy tokens. |
| 07 | Establishing correctness and benchmarking the baseline | Check the full model against Transformers. Record the first matched MiniLLM and vLLM results before tuning kernels. |

### Part III · Optimizing GPU execution

| # | Section | Focus |
| --- | --- | --- |
| 08 | Writing a first Triton kernel with RMSNorm | Trace [one fused kernel](../minillm/kernels/triton/rmsnorm.py), compare five implementations and [measure the full request](../benchmarks/rmsnorm/) against eager PyTorch and vLLM. |
| 09 | Online softmax and FlashAttention | Compare dense attention with a tiled calculation. Check the output and the size of intermediate tensors as context grows. |
| 10 | Implementing and optimizing decode attention | Time one query against the same KV prefix with PyTorch's optimized attention and Triton. Check decode time in the runner. |
| 11 | Implementing and optimizing prefill attention | Compare those backends on full prompts and chunks with a cached prefix. Measure prefill time and peak memory. |
| 12 | Optimizing matrix multiplication and fusing transformer operations | Start with library matrix multiplication and separate operations. Test kernel selection and fusion independently, then time the layer. |
| 13 | CUDA graphs, memory allocation and CPU overhead | Measure eager execution, then buffer reuse, then graph replay with the same buffers. Compare CPU launch gaps and token latency. |

### Part IV · Optimizing serving

| # | Section | Focus |
| --- | --- | --- |
| 14 | Request scheduling and continuous batching | Replay the same arrivals through serial and batched execution. Compare throughput, queue time and p95 latency. |
| 15 | PagedAttention and KV memory management | Compare contiguous and paged storage under one memory budget. Measure capacity, unused bytes and decode overhead. |
| 16 | Prefix caching and chunked prefill | Measure cold and warm requests with a shared prefix. Separately compare whole and chunked prompts while another request decodes. |

### Part V · Advanced optimization

| # | Section | Focus |
| --- | --- | --- |
| 17 | Weight quantization | Compare FP16 and quantized weights with the same FP16 cache. Compare quality, resident weight bytes and token latency. |
| 18 | KV cache quantization | Keep weights fixed and compare FP16 pages with quantized pages. Measure quality, bytes per token, capacity and decode time. |
| 19 | Speculative decoding | Compare target-only generation with drafting and verification. Include draft cost and report accepted tokens and total time. |
| 20 | End-to-end optimization and benchmarking against established engines | Re-run vLLM and MiniLLM on matched workloads. Show progress since 07, single-request latency, throughput under load and memory use. |

### Part VI · Extensions

| # | Section | Focus |
| --- | --- | --- |
| 21 | Mixture of Experts and multi-model inference | Check expert routing against the same MoE model's reference. Compare each model in isolation with the same model under mixed traffic. |
| 22 | Multimodal inference | Compare the custom vision-language path with its Hugging Face implementation on identical images and text. Check embeddings, tokens and first-token latency. |
| 23 | Multi-GPU inference and model parallelism | Compare one GPU with tensor or pipeline parallelism on the same model when it fits. Measure communication cost and scaling. |
| 24 | Disaggregated prefill and decode | Compare colocated and separate workers under the same traffic and total GPU budget. Include KV transfer time and tail latency. |

## Where the pieces fit

The [server](../minillm/server.py) and [guide examples](../guide/README.md) use the same [runner](../minillm/runner.py). The [Qwen3-8B forward pass](../minillm/model.py) uses [SDPA](../minillm/attention.py) and [contiguous KV buffers](../minillm/kv_cache.py). Transformers loads weights and checks our results. The [Triton decode experiment](../minillm/kernels/triton/attention.py) runs separately in the [kernel benchmark](../benchmark.py).

On SM120, the runner now uses [Triton RMSNorm](../minillm/kernels/triton/rmsnorm.py) by default. Set `MINILLM_RMSNORM=eager` to reproduce the earlier implementation. The [Section 08 commands](../guide/README.md#08--fuse-rmsnorm-in-triton) compare both paths.

The server defaults to 4,096 combined tokens. The [original Section 07 comparison](../benchmarks/baseline/) uses 1,152 slots and times generation from input IDs to output IDs. New runs go under `benchmarks/runs/`.

The maps below show the **target architecture**, including planned features. Solid arrows trace work. Dotted arrows indicate storage dependencies.

<details>
<summary>Expand the full engine map</summary>

```mermaid
flowchart TD
    request["Client sends POST /v1/responses"] --> messages["Assemble messages and conversation history"]
    messages --> tokenize["Apply chat template and tokenize"]
    tokenize -->|"Prompt token IDs"| queue

    subgraph engine["Generation engine"]
        queue["Request queue"] --> scheduler["Continuous batching scheduler"]
        scheduler --> prefill["Prefill a prompt or chunk"]
        scheduler -->|"Active sequence"| mode{"Decoding strategy?"}
        mode -->|"Standard"| decode["Decode one token"]
        mode -->|"Speculative"| draft["Draft model proposes tokens"]
        draft --> verify["Target model scores the proposals"]
        prefill -->|"More chunks"| scheduler
        prefill -->|"Final prompt scores"| select["Select next token"]
        decode -->|"Next-token scores"| select
        verify --> accept["Accept matching prefix and select continuation"]
        select --> stop{"Stop token or output limit?"}
        accept --> stop
        stop -->|"Continue"| scheduler
    end

    stop -->|"Done"| text["Tokenizer converts output IDs to text"]
    text --> response["Return response to client"]
```

Prefill, decode and verification all call the target model. Here is one forward pass through that model.

```mermaid
flowchart TD
    embed["Token embeddings"] --> qkv
    subgraph layer["Transformer layer · repeated"]
        qkv["Normalize and project Q, K, V"]
        qkv --> qknorm["Normalize Q and K per head"]
        qknorm --> rope["Apply RoPE to Q and K"]
        rope --> attn["Causal attention · prefill or decode kernel"]
        attn --> proj["Output projection and residual addition"]
        proj --> mlp["Normalize, apply feed-forward network, add residual"]
    end
    mlp -->|"After final layer"| head["Final normalization and vocabulary projection"]
    head --> logits["Token scores returned to caller"]
    attn -.->|"Write new K/V and read history"| cache["Per-layer KV cache"]
    cache -.-> pages["Paged storage · block tables and shared block pool"]
    cache -.-> kvquant["KV precision · floating point, INT8, or INT4"]
    layer -.-> weights["Model weights · floating point or quantized"]
```

**Continuous batching** lets requests join or leave the batch between turns. **Chunked prefill** breaks a long prompt into smaller turns. **Paged storage** gives a request more blocks of cache space as it grows.

**Speculative decoding** lets a smaller model propose several tokens for the target model to check together. **Quantization** changes how many bits store each number. It can apply separately to learned model weights and to the keys and values saved for a request.

</details>

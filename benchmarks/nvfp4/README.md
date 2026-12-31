# Batch-one Qwen3-8B on one RTX 5090

Can MiniLLM generate twice as many visible tokens per second as the fastest competing runtime we measured, while preserving answer quality?

The [frozen comparison](holdout.json) records the code revision, library hashes, model fits, prompts by hash, competitor settings and scoring rules before validation. The primary engine is [`prompt_tiles4`](runtime.py). DSpine proposes tokens and a four-bit Qwen verifier checks a tree of 32 positions. We also froze two [three-bit MLPs](diagnostics/three.md) that ran faster during screening. We’ll report them separately and keep the primary choice fixed.

## How to read the comparison

- **Speed.** Time 225 new IFEval instructions and 338 new GSM8K problems from formatted IDs to completion. Divide total visible output tokens by total wall time. Include prefill, copies, synchronization and the last pass. Use greedy decoding with thinking off, a 512-token output limit and a fresh logical cache per request.
- **Competitors.** Pick one configuration per runtime family on the screening set. Repeat the validation in reverse launch order. If replies, stops or recorded paths change, retain that engine’s first complete run and report the repeat separately. Recompute the fastest competitor in every paired bootstrap sample.
- **Quality.** Compare strict instruction grades and final numeric answers with the original FP16 model. Another 581 math problems contribute to quality only. Count exact replies including the stop ID separately. Similar task scores cannot establish identical behavior.
- **Other workloads.** Report SPEED-Bench, HumanEval and SQuAD separately. Keep those prompts out of configuration selection and the primary speed ratio.

[Set up the local server](REPRODUCE.md#prepare-a-local-server) or [reproduce the measurements](REPRODUCE.md).

## Why we started with the verifier

The measurements below describe the earlier DSpark prototype and isolate the effect of quantizing each half of the engine.

**Speed up Qwen first.** The FP8 [DSpark + PCTree prototype](../pctree/) spends about four fifths of each decode pass verifying the proposed tokens. Reading the feed-forward weights and multiplying by them takes half the pass on its own. We changed the target and draft separately to check that the diagnosis predicted a real speedup.

This is a batch-one, greedy Qwen3-8B experiment on one RTX 5090 with a 1,152-token context limit. The [HTTP server](../../minillm/server.py) defaults to FP16. You can also [serve the experimental decoder](REPRODUCE.md#run-the-http-server). [Build, run and grade the experiments](REPRODUCE.md).

### Which change mattered most?

| Decode configuration | Accepted drafts/pass | Decisions/pass | ms/pass | Visible tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FP8 control, `compact` | 4.330 | 5.330 | 7.514 | 682.0 |
| NVFP4 draft, `draft4` | 4.256 | 5.256 | 6.895 | 730.2 |
| NVFP4 verifier, `target4` | 4.351 | 5.351 | 4.972 | 1,012.6 |
| Both, `both4` | 4.260 | 5.260 | 4.356 | 1,127.7 |

These are [interleaved wall-clock trials](results.json) on 128 IFEval instructions and 192 GSM8K problems. The control and `both4` ran three times, each intermediate once alongside them. Each launch rotates execution order by request. The paired 95% interval for the throughput gain of `both4` over `compact` was **+61.0% to +69.9%**. The difference in acceptance was small enough for its interval to include zero.

One pass accepts zero or more draft tokens and makes one final target decision. That decision can end the reply. We time each request from formatted prompt IDs to completion, including prefill, GPU work, host synchronization, prompt copies and the last partial pass. Tokens/s counts only visible output IDs. Pass time excludes prefill. All prompts start with an empty logical cache. Tokenization, model loading, graph capture and warmups are outside the timer.

### Why a wider tree alone falls short

Replaying the FP8 drafter at [all 56,037 decision prefixes](../pctree/headroom.json) lets us ask how far the same proposals would go if extra verification slots were free. Doubling the budget to 64 raises progress from 5.33 to 5.75 decisions/pass. Even 256 slots yield 6.44. This measures the current ranking and draft model. A different proposer can move the curve.

The verifier reads roughly 5.44 GB of FP8 MLP weights per pass across 36 layers. At the [5090's nominal 1,792 GB/s](https://blogs.nvidia.com/blog/studio-ai-geforce-rtx-50-series-broadcast/), one stream of those weights alone would take 3.03 ms. The [CUDA trace](profile.json) measured 3.78 ms of MLP projections. Switching those matrices to four bits plus one eight-bit scale per 16 weights cuts the weight payload to 3.06 GB and the measured projection time to 2.04 ms. These byte counts come from matrix shapes. They estimate weight traffic. We did not collect DRAM counters for this table.

The trace covers eight windows of eight consecutive passes per policy, across two workloads and a range of cache lengths. A [separate replay with CUDA events](phases.json) measured **every pass**. Verification took 6.12 of 7.51 ms on FP8 and 3.58 of 4.35 ms on NVFP4. The latter went from 4.21 ms at contexts under 128 tokens to 4.73 ms above 511. GPU kernel sums include some profiling overhead. The wall-clock trials above include prefill and host work.

### How the earlier verifier works

1. [Fit the target weights](calibration.py) once using 60 development prompts and their frozen FP8 continuations. A damped inverse activation Gram matrix guides [quantization error feedback](feedback.cu), following the approach in [GPTQ](https://arxiv.org/abs/2210.17323). Each group tries 16 nearby scales and propagates its residual to later columns. The MLP input kernels also compare two activation scales at runtime.
2. [Pack for SM120a](matrix.cu). The tensor cores multiply E2M1 weights and activations with E4M3 block scales and FP32 accumulation. The target verifies 32 positions. The draft predicts 15 rows with one padding row. All four controls keep FP8 prefill, FP16 target KV, BF16 draft KV and the same tree layout.
3. [Build the tree](search.py). The fast drafter keeps the original 98,304-token proposal vocabulary, spreads neighboring IDs across 128 buckets and selects four candidates per bucket per depth. This reduces the parent-conditioned scoring problem to 512 candidates. The verifier can still choose any output ID.
4. [Choose a target token](engine.py). Each verified position gets scores for all 151,936 output rows. The highest 32 approximate scores are recomputed with the original FP16 head. A candidate missed by this shortlist cannot win the rerank.

The [causal replay](causal.json) took every reply through the same calibrated `both4` target in contiguous chunks without proposals. All 123,674 decisions on 716 requests, including stop IDs, matched the speculative run. This checks the tree, cache and commit logic for this numerical target. A quantized target can still disagree with the FP16 checkpoint.

# Batch-one Qwen3-8B on one RTX 5090

The frozen four-bit MiniLLM engine produced **1,526 visible tokens/s** on 563 held-out requests. vLLM was fastest among the eight competitors at **675 tokens/s**. That gives **2.26×** throughput with a 95% paired interval of **2.21–2.31×**. The speed target held on this mix. Quality changed with the task, and only 98 of 1,144 full replies matched the original FP16 model.

[Speed and quality by engine](../quality5090/README.md) · [Raw measurements and audits](evidence/README.md) · [Run the server](REPRODUCE.md#prepare-a-local-server) · [Reproduce the comparison](REPRODUCE.md#check-the-frozen-comparison) · [Future work](NEXT.md)

## What we froze

[The lock](holdout.json) was committed at `2ba56ae` before generating any held-out replies. It identifies the engine source at `66cd670`, binary and calibration hashes, prompt digests, scoring rules and a representative for each competing runtime. The fastest configurations we found during screening define this comparison. Other builds, settings, hardware and workloads can change the ranking.

The primary [`prompt_tiles4` engine](runtime.py) uses an FP8 prompt pass. DSpine proposes a tree of 32 positions and a four-bit Qwen3-8B verifier checks them. We also froze two [three-bit MLP variants](diagnostics/three.md). Only the gate, up and down weights in the 36 decode layers change. The two variants are secondary comparisons. We kept the primary choice fixed after seeing the results.

| Decoder | Visible tokens/s | Ratio to vLLM | Correct answers/s | Strict IFEval / 225 | GSM8K / 919 | Exact FP16 replies / 1,144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 reference | 90 | 0.13× | 0.38 | 165 | 845 | 1,144 |
| vLLM with XPress | 675 | 1.00× | 2.72 | 166 | 777 | 29 |
| MiniLLM four-bit | 1,526 | 2.26× | 6.63 | 175 | 831 | 98 |
| MiniLLM three-bit, dual table | 1,704 | 2.52× | 7.38 | 173 | 839 | 79 |
| MiniLLM three-bit, fixed table | 1,670 | 2.47× | 7.41 | 178 | 828 | 68 |

The [primary results](evidence/study.json) and [secondary comparisons](evidence/secondary-panel.json) use the same inputs. Each engine generated its own replies. SGLang led the competitors on correct answers per second at 2.78. MiniLLM's four-bit result was **2.38×** that rate, with a 95% interval of 2.28–2.48×.

### Timing and quality

- **Time the complete request.** Start with formatted token IDs and finish when the reply is ready. Include prefill, copies, synchronization and the last pass. Divide total visible tokens by total wall time. The four-bit run generated 110,243 tokens in 72.24 seconds. vLLM generated 111,246 in 164.79 seconds. These are warm, single-request engine timings. They exclude HTTP transport, tokenization and detokenization.
- **Hold the workload constant.** Use one RTX 5090, batch one, greedy decoding, thinking disabled, 1,152 context positions, at most 512 new tokens and a fresh logical cache per request. Time 225 new IFEval instructions and 338 new GSM8K problems. Grade another 581 math problems without including them in the speed metrics. Compare the complete output IDs and terminal decision separately.
- **Repeat in reverse order.** The two four-bit launches delivered 1,526.5 and 1,525.6 tokens/s. We averaged request times for matching repeats. ExLlamaV3 changed 109 of 1,144 replies, so we retained its first complete launch under the frozen rule. [The repeat analysis](evidence/study.json) records both outcomes.
- **Recompute the fastest rival.** Each of 10,000 paired bootstrap draws resamples whole requests within each timed task. SGLang led on instructions, where the four-bit ratio was 2.22×. vLLM led on math, where it was 2.12×. The two additional [predeclared XPress settings](evidence/other-xpress-settings.json) reached 669 and 670 tokens/s on the combined mix.

The [paired task grades](evidence/study.json) put the four-bit model 4.44 percentage points above FP16 on strict instruction following and 1.52 points below on math. Their 95% intervals were +0.89 to +8.44 and −3.05 to 0.00 points, respectively. There was no prespecified quality-equivalence margin.

On [261,632 WikiText predictions](../quality5090/README.md), four-bit MiniLLM reached 52.81% accuracy compared with 52.18% for vLLM and 53.67% for FP16. The dual-table and fixed-table variants reached 52.08% and 51.86%. The comparison includes perplexity, KL divergence and agreement with FP16 for all eight competitors. MiniLLM and tqLLM need a separate full-head readout for perplexity and KL.

### Why the speedup held

MiniLLM advanced **5.60 decisions per verifier pass** compared with **3.80** for vLLM. Total request time divided by verifier calls was **3.67 ms** versus **5.64 ms**, including each request's share of prefill. Both factors contributed to the [measured ratio](evidence/costs/fresh.json). In a separate [GPU replay](evidence/costs/phases.json), verification took 2.87 ms of the 3.46 ms decode pass.

[The causal replay](evidence/costs/precision.json) reproduced all 188,924 four-bit decisions on 1,144 held-out requests, including stops. The corresponding replays passed for all 188,829 dual-table and 186,742 fixed-table decisions. This checks the speculative path against its own numerical target. Replacing the four-bit decoder's shortlist with a full FP16 vocabulary projection of the same hidden states changed 37 decisions. The prompt cache check matched on all 1,144 requests.

## Where the result changes

The [transfer workloads](evidence/transfer.json) use 2,474 additional disjoint requests. They run once per engine, separately from the primary speed claim.

| Workload | MiniLLM four-bit | Fastest competitor | Speed ratio | Quality check |
| --- | ---: | ---: | ---: | --- |
| SPEED-Bench, 249 first turns | 1,544 | SGLang 733 | 2.11× | 0 complete replies identical to FP16. No task grade. |
| HumanEval, 164 functions | 3,944 | vLLM 1,734 | 2.27× | 133 tests passed, vLLM 135, FP16 140 |
| SQuAD, 2,061 short answers | 423 | vLLM 355 | 1.19× | 1,546 exact answers, vLLM 1,595, FP16 1,511 |

Rates are visible tokens/s. On SPEED-Bench, the multilingual and retrieval subsets reached 1.73× and 1.86×. On the [separate output-limit check](evidence/context/length.json), one-token requests reached 1.31× vLLM. An 8,188-token synthetic lookup took 369 ms for a one-token response against vLLM's 221 ms. Prompt processing can dominate short answers.

SGLang saved the complete SPEED-Bench group, then its idle check reported 59 unaccounted KV slots. We kept the original file, verified its digest, and reran only the unstarted HumanEval and SQuAD groups in a fresh process with the same settings. Both completed. The scheduler failure remains a reliability caveat.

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

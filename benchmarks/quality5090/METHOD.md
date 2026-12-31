# How the supplementary quality check works

This is a follow-up to the [locked RTX 5090 study](../nvfp4/holdout.json). The original protocol included one WikiText check for the primary engine and an FP8 control. The expanded comparison was requested **after** model selection and the start of independent validation. Its results have no role in picking a winner, fitting weights or changing the generation benchmark.

## One stream of tokens

[The original reader](../nvfp4/language.py) verifies the raw WikiText-2 test parquet at [dataset revision b08601e](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). It joins the text column with two newlines, uses the pinned Qwen3-8B tokenizer without special tokens, and drops the 70 tokens left after 292 disjoint 1,024-token windows. No chat template or BOS token is added. All workers load the same array of little-endian int64 IDs. Its SHA-256 is `9a590bbe468c4971af409387aaac3a7e917bcf6503ef5a8588b501128c84483b`.

Start each window with empty context. Every scored distribution is conditional on **the original text so far**, even if the model would have chosen a different token. The first 128 tokens are context only.

| Step | Input index | Label index |
| --- | --- | --- |
| Initialize KV | 0–126 | Excluded |
| First scored prediction | 127 | 128 |
| Last scored prediction | 1,022 | 1,023 |

That gives 896 scored labels per window and 261,632 total. A verifier can consume several inputs at a time because its attention mask prevents each from seeing any later token. For speculative paths, the [recorder](trace.py) keeps the original scores before the forced choice. It invalidates the entire suffix after a wrong draft input, checks the prefix at each retained position and requires an exact continuation. SGLang selects committed tree ancestors explicitly. If any required position is missing, the run fails.

## What the numbers mean

The [FP16 reference](reference.py) uses the original Qwen3-8B weights at revision `b968826d9c46dd6066d109eabc6255188de91218`. It records the final normalized hidden state at each scored position from a causal forward pass. Each scorer checks the hashes of these states and the FP16 output matrix before applying the same 128-row projection. We check the FP16 prediction hash, accuracy and log loss across workers, and compare the primary results against the [original audit](../nvfp4/evidence/costs/precision.json).

- **Perplexity** is the exponential of the mean negative log probability of the actual WikiText label. We average losses before exponentiating. This corpus preparation and excluded prefix matter when comparing with other published values.
- **Next-token accuracy** is the fraction of reference text labels predicted correctly. **Top-1 agreement** is the fraction of predictions equal to the FP16 choice, including cases where both are wrong. The two measurements use the target's greedy decisions. For a complete logit vector we take its maximum, with ties going to the first ID. A shortlist implementation supplies its own chosen ID.
- **KL** is the mean over positions of `sum(p * (log(p) - log(q)))`, where `p` is FP16 and `q` is the evaluated distribution. We use the full 151,936 output rows, FP32 log-softmax, natural logarithms and no temperature, top-k filtering or smoothing.
- **Uncertainty** uses 10,000 paired bootstrap samples of whole windows, seed 5090. Both sides use identical window multiplicities. We report the 2.5th and 97.5th percentiles, with PPL changes computed from differences in mean log loss. These intervals describe variation across windows, with no correction for testing multiple comparisons.

A shortlist is a decision procedure. Its final scores omit most vocabulary IDs. Setting every omitted probability to zero yields infinite loss if even one true label is absent. [The scorer](common.py) keeps the selected decisions separate from a supplementary complete readout. We can measure the impact on top-1 decisions directly, but cannot assign a finite native perplexity or KL to that last shortlist. We never treat the initial screening scores as the final distribution.

In [results.json](results.json), check `native_ppl_kl_available` and `ppl_kl_source` on each WikiText row. Where the flag is false, `ppl` and `kl_from_fp16_nats` refer only to the named diagnostic. Paired differences list the sources in the same order as the subtraction. The [window data](windows.json) includes separate counts for the actual decisions (`selected`) and the complete readout (`dense`). It also records how often they differ. The report checks the target weight hashes and the two three-bit fits before aggregating.

## What actually ran

Each target uses the model files from its speed run. The [configuration lock](../nvfp4/holdout.json) fixes the policy per family, including each draft, KV type, numerical target and software version. Only the quality instrumentation depends on the target. There are three kinds of measurement.

**Live generation trace.** Use the original runtime and speculative decoder while feeding back the WikiText continuation. Compute the metrics on the target scores, never the forced choices.

| Runtime | Observation point |
| --- | --- |
| [vLLM](vllm.py) | XPress with the frozen four passes, 128 candidates, separate projections and FP8 draft. Use vLLM's trace replay and observe target logits before sampling. |
| [SGLang](sglang.py) | Run the packed Arbora scorer and the 64-slot tree. Override the decisions supplied to tree acceptance, then collect original logits on the committed path. |
| [TensorRT-LLM](tensorrt_llm.py) | Record the DFlash target worker's scores in the captured graph before applying forced decisions. Use the frozen Zeng draft. |
| [ExLlamaV3](exllama.py) | Use the actual 3-bit EXL3 file and DFlash draft. Record the target forward result before substituting the continuation. |

The first three share NVIDIA's NVFP4 body, the calibrated NVFP4 LM head and BF16 KV. We check both shard digests. Each runtime executes independently, so numerical differences between them remain visible. The extra instrumentation can change memory use and timing. An initial SGLang scorer attached to the lazy import and failed the continuation check. An initial TensorRT-LLM launch failed during sampler initialization because the scorer created buffers in inference mode. Both attempts contributed zero rows. The corrections are confined to the evaluation processes.

**Native verifier replay.** Use the benchmarked target implementation and its weight files with contiguous causal inputs. These scores describe the target. They bypass proposal scheduling and can differ from scores on a branched path or under a different prefill kernel.

| Runtime | Observation point |
| --- | --- |
| [llama.cpp](gguf.cpp) | Load the pinned Q4_K_S GGUF using the original library and Flash Attention. Request logits on eight consecutive rows through `llama_process`. |
| [TensorRT Edge-LLM](edge.py) | Bind the saved `quick64/spec_base.engine` and its original external FP16 tensors, including the LM head. Use FP8 KV, the prefill profile, then 64 causal slots in the verifier profile. Compare selected prefix predictions with the original generation API. This uses [NVIDIA's v0.12.2 bindings](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/7ad7470671b08f2061a94849f0ca85275ed55c00/cpp/runtime/exec/registryBuilder.cpp) and [phase dimensions](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/7ad7470671b08f2061a94849f0ca85275ed55c00/cpp/runtime/config/llmEngineConfig.cpp). |
| [torch.compile](torch_chain.py) | Use the frozen compiled NVFP4 target and FP8 head in the benchmark runner's 16-row contiguous verification path. Observe the head output just before argmax. |

**Native decisions with a separate distribution check.** Use the actual shortlisted choices for accuracy and agreement. The complete readout is a diagnostic for PPL and KL.

- [MiniLLM](minillm.py) uses the frozen FP8 prompt path and NVFP4 verifier. Both 3-bit variants replace only the gate, up and down weights in all 36 decode layers using their own saved fits. We record the actual 256 candidate IDs, the selected token and the same final hidden state. We project that state through the full original FP16 head for the distribution check.
- [tqLLM](gguf.py) uses the benchmarked Q3_K_S file, BF16 KV and eight verification rows. The pinned build warns that its requested exact mode uses the approximate Qwen path. Its four-bit screen keeps 16 candidates for int8 rescoring. We count labels strictly below the 16th score, a lower bound on exclusions because of ties. A separate invocation of the native library with `set_full_logits(true)` computes a full int8 head readout. To check the unexpected 100% top-1 match, we repeated both runs and counted how often the screening winner changed during reranking. It changed 18,844 times. The repeat reproduced every original per-window metric and prediction hash.

### Edge-LLM cross-checks

The generation API exposes token IDs. To obtain complete logits, we bound the actual TensorRT plan directly. The data in [windows.json](windows.json) includes hashes of the saved plan, configuration and external weight shards. The original runtime ran on the same card with prefix reuse disabled. We changed the second half of one 64-position verification block and checked that every logit in its first half stayed identical.

The first check compared the verifier's prediction to a fresh prefill ending at the same token. We required 90% agreement as a sanity check and **two lengths failed**. We preserved this outcome and added a direct check of each execution profile against the native runtime. This second check distinguishes a binding error from a difference between prefill and verification.

| Prefix length | WikiText scoring path vs fresh prefill | Direct prefill vs live prefill | Direct verifier root vs live root |
| ---: | ---: | ---: | ---: |
| 127 | 292 / 292 | 292 / 292 | 291 / 292 |
| 128 | 261 / 292 | 290 / 292 | 292 / 292 |
| 191 | 257 / 292 | 291 / 292 | 290 / 292 |
| 1,023 | 266 / 292 | 292 / 292 | 292 / 292 |

The first numeric column compares token IDs. Its 127-token row is a prefill control, excluded from the WikiText scores. The last two columns compare the first and second tokens of a native eight-token reply with the direct plan, conditioning on the same input. Six IDs differed. All six were exact ties, so the live choice attained the maximum score in **2,336 of 2,336** comparisons. [The runtime's two-stage reduction](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/7ad7470671b08f2061a94849f0ca85275ed55c00/cpp/kernels/speculative/speculativeKernels.cu#L1277-L1380) resolves ties in a different order from first-index argmax.

Across all seven post-prefill decisions per reply, 8,079 of 8,176 IDs matched and 8,100 attained the maximum. The remaining 76 disagreements occurred after the first verify slot. We report the saved plan's **causal verifier replay** only. These measurements cannot establish exact agreement with a live DSpark tree or with a full-prefill score. These extra probes contribute no WikiText predictions or timing samples.

## Speed and quality come from different runs

[The report](report.py) joins by locked policy. Speed is total visible output tokens divided by total time for 225 IFEval and 338 GSM8K requests. The original repeat rules apply. Correct answers per second uses those same 563 requests. Another 581 math answers contribute only to grades and exact reply comparisons. The complete reply comparison includes the stop decision. All generation figures can be recomputed from the [paired samples](../nvfp4/evidence/samples.json) and [secondary panel](../nvfp4/evidence/secondary-panel.json).

For speed, resample whole requests separately within each task and reselect the fastest competitor on every draw. For differences in grades, compare each pair on the same requests and keep the two math splits separate in resampling. Both use 10,000 draws with seed 5090. These are request-level intervals. They do not estimate day-to-day changes in GPU speed.

WikiText contributes no timing samples. A lower PPL on this corpus does not establish equal task performance or identical free-running replies. The comparisons describe the tested configurations and request mix. They cannot isolate the causal effect of weight precision from all other differences between engines.

## Reproduce the checks

After installing the project's Python dependencies, run from the repository root. The first two commands use only the published numerical data and CPU tests.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m benchmarks.quality5090.report
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_quality5090.py
```

Replaying the GPU measurements requires the original weight files, calibrated artifacts, runtime environments and engine builds. These are local benchmark assets. See [setup](../nvfp4/REPRODUCE.md), [Arbora](../nvfp4/comparison/arbora.md), [llama.cpp](../nvfp4/comparison/llama.md) and [tqLLM](../nvfp4/comparison/tqllm.md). The [single-run launcher](run_one.sh) records the exact module arguments and local directory layout, including the original `safe` and `run` environment wrappers and the local Edge container. On another machine use those same arguments in the corresponding environment. The launcher assumes the private staged tree exists. It does not fetch weights, rebuild engines or change the fits.

```bash
export X=benchmarks/runs/limits-25b50c4 F=benchmarks/runs/forktree-ace8de1
export V="$PWD/$X/v" W="$(mktemp -d "$PWD/$X/quality-XXXXXXXX")"
Q=benchmarks/quality5090
bash "$Q/build_gguf.sh" "$X/lcpp" "$X/tq187" "$W"
for target in reference vllm sglang tensorrt_llm minillm dual3 fixed3 \
              torch_compile llama_cpp tensorrt_edge exllamav3 tqllm
do
    bash "$Q/run_one.sh" "$target" || break
done
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m benchmarks.quality5090.report \
    --work "$W" --out "$W/export"
```

The private folder holds IDs, reference states and the FP16 output matrix. Export only the per-window numbers, provenance hashes and aggregate report. Keep this work off the GPU during timed validation.

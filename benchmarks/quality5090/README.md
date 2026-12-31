# Speed and next-token quality on one RTX 5090

**Four-bit MiniLLM generated 1,526 tokens/s at batch one, 2.26× the fastest tested competitor, vLLM.** On WikiText, it beat vLLM, SGLang and TensorRT-LLM by 0.54–0.63 percentage points of next-token accuracy. FP16 and ExLlamaV3 were more accurate. The two three-bit MLP variants trade away more accuracy for another 9–12% throughput.

[Measurement details](METHOD.md) · [All estimates and intervals](results.json) · [Per-window data and hashes](windows.json) · [Frozen study](../nvfp4/README.md) · [Settings](../nvfp4/holdout.json)

## One score per next token

We fed every target the same WikiText-2 test IDs. Each of 292 non-overlapping 1,024-token windows starts from an empty cache. The first 128 tokens supply context, leaving **261,632 predictions**. Every target sees the true preceding tokens, including after a mistake. The original FP16 teacher made 140,426 correct predictions. Its top-1 prediction hash matched across all scorers.

**Accuracy** measures correct guesses against the text. **FP16 agreement** measures how often the guess matches FP16. We use the benchmarked target's greedy choices, taking the first maximum when scoring full logits. Lower perplexity (PPL) means more probability on the true text. Lower KL from FP16 (nats/token) means a closer distribution. Speed comes from the separate, frozen generation runs.

| Engine | Tokens/s | PPL | Accuracy | FP16 agreement | KL | PPL and KL source |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-8B FP16 | 90.0 | 9.9982 | 53.67% | 100.00% | 0.0000 | Reference |
| MiniLLM four-bit | 1,526.1 | 10.4427 | 52.81% | 87.75% | 0.0952 | Diagnostic |
| MiniLLM three-bit dual | 1,704.1 | 10.9320 | 52.08% | 83.72% | 0.1771 | Diagnostic |
| MiniLLM three-bit fixed | 1,669.8 | 11.0578 | 51.86% | 82.69% | 0.1984 | Diagnostic |
| vLLM | 675.1 | 10.5273 | 52.18% | 84.78% | 0.1344 | Live trace |
| SGLang | 664.1 | 10.5352 | 52.26% | 84.80% | 0.1337 | Live trace |
| tqLLM | 560.2 | 11.2732 | 51.39% | 81.39% | 0.2188 | Diagnostic |
| TensorRT Edge-LLM | 535.2 | 10.3033 | 52.64% | 86.19% | 0.1187 | Verifier |
| llama.cpp | 530.2 | 10.4540 | 52.82% | 89.16% | 0.0726 | Verifier |
| torch.compile | 451.4 | 10.4309 | 52.58% | 86.07% | 0.1191 | Verifier |
| TensorRT-LLM | 422.3 | 10.5323 | 52.19% | 84.82% | 0.1340 | Live trace |
| ExLlamaV3 | 378.8 | 10.3294 | 53.00% | 89.25% | 0.0762 | Live trace |

**Live trace** captures logits before forcing the next WikiText token in the actual speculative runtime. **Verifier** uses the benchmarked target directly on consecutive positions, bypassing draft scheduling. **Diagnostic** means finite PPL and KL are unavailable for the final runtime shortlist. Those two columns use a separate complete output projection. No row uses a reconstructed model or a substitute checkpoint.

## Where does quality change?

- **Against the fastest competitor**, four-bit MiniLLM gained 0.63 points of accuracy over vLLM (paired 95% interval +0.52 to +0.73) and 2.97 points of top-1 agreement. Its full-head PPL was 0.80% lower than vLLM's native PPL. Different output paths make the direct accuracy comparison more informative.
- **Against ExLlamaV3**, MiniLLM was 4.03× faster and 0.19 points less accurate (−0.28 to −0.09). It agreed with FP16 1.50 points less often. Against llama.cpp, MiniLLM was 2.88× faster. The accuracy difference was −0.01 points (−0.11 to +0.08), while llama.cpp had 1.41 points higher agreement and lower KL.
- **TensorRT Edge-LLM** had the lowest competitor PPL at 10.3033 in verifier replay. Four-bit MiniLLM had 1.35% higher diagnostic PPL and 0.17 points higher accuracy. PPL also rewards assigning probability to the right token when it comes second or third.
- **Against FP16**, four-bit MiniLLM lost 0.86 points of accuracy (−0.95 to −0.77). Its diagnostic PPL increased 4.45% (+4.12% to +4.76%). Only 87.75% of its next-token choices matched FP16.
- **Within MiniLLM**, the dual-table three-bit fit gained 11.7% speed over four-bit, lost 0.73 points of accuracy (−0.84 to −0.63) and raised full-head PPL 4.69%. The fixed-table fit gained 9.4%, lost 0.95 points (−1.06 to −0.83) and raised PPL 5.89%. Both variants change only the gate, up and down weights in all 36 decode layers. This is the closest comparison of the cost of lower precision.

Against vLLM, the dual-table variant reached **2.52×** throughput. Its accuracy difference of −0.11 points (−0.22 to +0.01) was too small to resolve on this sample. The fixed-table variant reached **2.47×** and lost 0.32 points (−0.45 to −0.19). Both diverged further from FP16 than vLLM, by 1.06 and 2.09 points of top-1 agreement respectively.

These are paired comparisons across whole windows. The intervals describe this corpus and have no multiple-comparison adjustment. The study specified no margin for an acceptable quality loss, so these results cannot establish equivalence. Four-bit remains the primary configuration selected before validation.

## What happens when the models write their own replies?

We timed 225 IFEval instructions and 338 GSM8K questions with greedy generation at batch one. **Correct/s** counts successful requests per second on those same 563 prompts. The math grades and exact-reply counts also include 581 untimed math problems. An exact match requires every generated ID and the same stopping decision.

| Engine | Correct/s | IFEval / 225 | GSM8K / 919 | Identical to FP16 / 1,144 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B FP16 | 0.38 | 165 | 845 | 1,144 |
| MiniLLM four-bit | 6.63 | 175 | 831 | 98 |
| MiniLLM three-bit dual | 7.38 | 173 | 839 | 79 |
| MiniLLM three-bit fixed | 7.41 | 178 | 828 | 68 |
| vLLM | 2.72 | 166 | 777 | 29 |
| SGLang | 2.78 | 164 | 825 | 20 |
| tqLLM | 2.35 | 164 | 787 | 7 |
| TensorRT Edge-LLM | 2.22 | 168 | 827 | 23 |
| llama.cpp | 2.31 | 162 | 833 | 49 |
| torch.compile | 1.88 | 167 | 802 | 26 |
| TensorRT-LLM | 1.81 | 168 | 832 | 22 |
| ExLlamaV3 | 1.62 | 167 | 822 | 39 |

SGLang led the competitors on correct answers per second. Four-bit MiniLLM achieved **2.38×** that rate (95% interval 2.28–2.48×). Its GSM8K score exceeded vLLM by 5.88 percentage points (+3.70 to +8.05), and trailed TensorRT-LLM by one question. The 98 exact FP16 matches show how quickly small differences can change an entire reply. [Transfer tests](../nvfp4/README.md#where-the-result-changes) show a smaller speedup on short answers and fewer passing HumanEval tests than FP16.

## Limits of the comparison

- **MiniLLM** selects from 256 candidates. The actual shortlist omitted the true label 15,976 times for four-bit, 16,498 for dual-table and 16,831 for fixed-table. Assigning zero probability outside the shortlist would give infinite log loss. The diagnostic projects the same hidden states through the full FP16 head. This changed 619, 595 and 620 top choices, respectively, each under 0.25%.
- **tqLLM** first narrows the search to 16 candidates. At least 37,912 true labels fell below that cutoff. Rescoring changed 18,844 preliminary winners. A fresh run with the library's full int8 output mode supplies its diagnostic PPL and KL. The final greedy choices agreed across both runs on every position.
- **TensorRT Edge-LLM** uses its saved engine directly. The live runtime chose a maximum-scoring ID on every matched prefill and verifier-root probe. Later positions can differ, especially if the entire prefix is recomputed in prefill. See the [profile checks](METHOD.md#edge-llm-cross-checks).
- **Scope** is one Qwen3-8B workload on one RTX 5090. We reused the locked speed results. WikiText was supplementary and played no part in choosing configurations. The timing comparison covers the fastest configurations found in the [screening runs](../nvfp4/evidence/README.md).

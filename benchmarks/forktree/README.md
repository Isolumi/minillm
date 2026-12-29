# Branch-specific speculative decoding on one RTX 5090

This experiment runs Qwen3-8B at batch one. It leaves [the FP16 server runner](../../minillm/runner.py) unchanged. Every speculative variant uses the same [16-position DFlash checkpoint](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16). Each verification pass has 32 slots for the last known token (the root) and up to 31 proposed continuations. All variants can skip drafting for a matching prompt span.

## Results

On the 320-request mix, the fastest version accepted **3.453 draft tokens per pass** versus 3.134 in the previous prototype (+10.2%). Each pass also contributes one target decision. Timings below pool three independent launches on the same 5090. [Measured results](results.json) include per-launch timings, paired intervals, input hashes and quality checks.

| Search | Accepted drafts/pass | Total tokens/pass | Kept ≥1 draft | Kept ≥4 drafts | ms/pass | Visible tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived prototype (`original`) | 3.134 | 4.134 | 90.01% | 28.10% | 7.668 | 523.1 |
| Ordered control (`ordered`) | 3.168 | 4.168 | 90.42% | 28.45% | 7.673 | 527.0 |
| GPU control (`tail`) | 3.172 | 4.172 | 91.17% | 28.24% | 7.624 | 530.8 |
| Branch scoring (`fork`) | 3.377 | 4.377 | 90.75% | 32.42% | 7.627 | 555.8 |
| + request history (`local`) | 3.443 | 4.443 | 90.55% | 32.63% | 7.633 | 563.5 |
| + confidence weighting (`adaptive`) | 3.449 | 4.449 | 90.71% | 32.85% | 7.635 | 564.1 |
| + FP8 draft conditioning (`hybrid`) | 3.453 | 4.453 | 90.58% | 32.79% | 7.568 | 569.4 |

With the same ordered verifier, the fastest variant saved **861 passes** (13,446 → 12,585) for exactly the same 56,058 visible IDs. Excluding prompt-copy passes, the archived prototype accepted 3.119 drafts per pass and the fastest variant accepted 3.433.

The GPU control executes the same lookups as `fork` with both PMI weights set to zero. Switching the weights on raised accepted drafts by 6.46%. Average pass time rose 3.0 microseconds, including the effect of visiting different prefixes. Moving planning and commit off the CPU more than covered this change. The confidence adjustment had a small, uncertain benefit. The FP8 draft projections saved another 67 microseconds per pass.

Throughput increased 8.86% over the archived prototype (paired 95% interval 7.3% to 10.6%). On 160 separate prompts, throughput rose 8.39%, from 490.1 to 531.2 tokens/s. Accepted drafts rose from 2.863 to 3.142 per pass and pass time fell from 7.70 to 7.60 ms.

### Where the extra matches come from

A separate [audit](diagnostics/branches.py) built both trees on the same DFlash logits at each of the GPU control's 13,373 draft passes. It excluded 60 prompt-copy passes. After generation, we compared both trees with the verified reply. A fork is the first position where the reply takes a different token from DFlash's raw top choice.

| Matched tokens | Before the fork | At the fork | After the fork |
| --- | ---: | ---: | ---: |
| GPU control | 29,574 | 8,111 | 4,532 |
| Branch scoring | 29,661 | 8,326 | 7,287 |
| Difference | +87 | +215 | **+2,755** |

Branch scoring matched more tokens on 2,757 passes, fewer on 814 and the same number on 9,802. **90% of the net gain came after the fork.** This diagnostic holds starting prefixes fixed. The live benchmark lets each search advance at its own pace.

### Output checks

**All six policies using ordered attention returned identical IDs, including stops, on all 716 prompts.** The archived prototype agreed on 271 replies. To locate the difference, [an untimed check](diagnostics/causal.py) replayed each answer through the original FP8 target with contiguous causal attention. Each query could see only its own prefix. We compared every greedy prediction with the next ID already recorded, including positions after a mismatch.

| Source of the reply | Complete replies matching contiguous FP8 | Decisions differing from contiguous FP8 |
| --- | ---: | ---: |
| Archived prototype | 271 / 716 | 2,196 / 124,577 |
| Fastest ordered search | **716 / 716** | **0 / 125,413** |

We scored task quality separately from exact agreement with the FP16 runner.

| Runner | Math on main + extra prompts | Math on reserve | Formatting | Exact replies vs FP16 |
| --- | ---: | ---: | ---: | ---: |
| Archived prototype | 236 / 256 | 90 / 96 | 78 / 92 | 123 / 716 |
| Ordered policies | 233 / 256 | 89 / 96 | 78 / 92 | 130 / 716 |
| Regular FP16 | 230 / 256 | 90 / 96 | 77 / 92 | 716 / 716 |

The ordered policies solved 322 of 352 math problems, compared with 326 for the archived prototype and 320 for FP16. They fixed two answers the prototype missed and lost six it had right. The limited checks cannot establish quality equivalence.

## What changes on a fork

Suppose one branch ends in “New York” and another in “New Jersey”. The old search gives “City” the same score at the next position on both branches. [DForkTree](https://arxiv.org/html/2611.12356v2#S4) suggests correcting each branch using its last two tokens. The target still chooses every token that reaches the reply.

1. Keep DFlash's top 32 candidates at each of the 15 future positions. The first prediction stays unchanged. For later candidates, [the GPU planner](search.cu) estimates how much the branch suffix increases or decreases each candidate's probability relative to its unigram frequency. It uses smoothed trigram counts, backing off to bigrams and then unigrams.
2. Add a weighted log ratio (PMI, clipped to ±10) to the draft log probability. Normalize with the probability mass outside the shortlist intact. After any departure from the raw top-1 sequence, the path keeps the off-branch weight even when it rejoins that sequence.
3. One warp selects the 31 most likely prefixes by cumulative cost. Each lane tracks one parent's cheapest remaining child. The tree, ancestor masks, path selection and KV compaction stay on the GPU. The host reads the accepted IDs once per pass.

We used the [authors' released counts](https://github.com/Perseus037/DForkTree/releases/tag/v0.1.0). Their Qwen3.5 vocabulary differs from Qwen3's. Only 281 of the 131,586 shared BPE pieces kept the same ID. [The loader](native.py) matches identical pieces, retaining 99.32% of the trigram occurrences in the file. Unmapped candidates get zero PMI. All policies share about 513 MiB of static tables. We haven't audited the third-party corpus for evaluation overlap.

## Controls

| Policy | Change |
| --- | --- |
| `original` | Recreate the prototype's Python heap, top-32 renormalization, masked physical KV order and host commit. |
| `ordered` | Keep that search and commit. Gather each query's ancestors in logical token order and fuse the final attention cast. |
| `tail` | Move search and commit into CUDA graphs. Preserve omitted probability mass. Set both PMI weights to zero. |
| `fork` | Turn on branch scoring with weights 0.20 on the raw top-1 path and 0.45 after a fork. |
| `local` | Add 0.5 for a bigram seen in this request, or 2.0 for a trigram. Seed with the prompt and first output. Only committed tokens extend the history. |
| `adaptive` | With the same history, use `0.41 − 0.30 × P(previous top-1)` on the main path and 0.35 elsewhere. |
| `hybrid` | Use FP8 for two draft conditioning projections during verification. All target computations stay the same as in `adaptive`. |
| `reference` | Run the regular FP16 MiniLLM runner separately for output and task comparisons. |

**Why two controls?** The original verifier masked siblings but accumulated attention in physical slot order. Moving a valid KV pair across a tile boundary could change rounding, then alter an FP8 activation and eventually the reply. [Ordered attention](kernels.py) reads the same logical KV sequence regardless of where the search puts a branch. Compare `fork` with `tail` to isolate scoring and with `ordered` to include search overhead. Compare with `original` for the actual before/after result. [The recorded signatures](control.json) cover every output ID, stop token, pass length and prompt-copy decision from the archived prototype.

## Measurement

- The main mix has 128 [IFEval](https://huggingface.co/datasets/google/IFEval) prompts and 192 [GSM8K](https://huggingface.co/datasets/openai/gsm8k) problems, up to 512 generated IDs each. The reserve mix uses 64 and 96 additional prompts. We chose weights on 80 separate development prompts.
- Full runs add 80 [MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) first turns capped at 128 IDs, 64 math problems and 92 single-rule formatting prompts. [Mechanical checks](data.py) grade a final numeric line and seven formatting rules. These checks cover only a subset of task quality. We don't compute the official IFEval score.
- Each prompt starts with an empty logical cache. We rotate policy order, exclude model loading, graph capture and warmup, and time from formatted prompt IDs to generated IDs. Throughput counts visible output only and includes prefill. Wall time per pass is elapsed time after synchronized prefill divided by verification passes, including search, commit, history updates and transfers.
- A pass with three matched draft edges and one target decision advances four tokens. Pass lengths include terminal decisions and exclude the token produced by prefill. A pass advances by at least two tokens when the verifier follows any child of the root. Prompt-copy passes count in all metrics.
- [The report](report.py) verifies input hashes and deterministic repeats, pools totals and resamples paired prompts 10,000 times within each workload. Repeats of the same prompt stay together. Intervals describe variation over prompts on this machine.

## Reproduce

Use the [pinned environment and target download](../../README.md#run) from the repo root, with an idle RTX 5090, CUDA 13, a C++ compiler and the project's NVIDIA wheels. The experiment uses SM120, PyTorch's private FP8 and flash-attention calls, and three pinned cuBLASLt algorithms. It checks the plan configurations before use. The benchmark-only data reader can stay outside the project environment.

```bash
work=benchmarks/runs/forktree
uv pip install --python .venv/bin/python --target "$work/deps" --no-deps pyarrow==27.0.0
export PYTHONPATH="$PWD/$work/deps:$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m benchmarks.forktree.prepare --work "$work"
bash benchmarks/forktree/build.sh "$work"
export MINILLM_FORK_WORK="$PWD/$work"
.venv/bin/python -m pytest -q tests/test_forktree.py
```

All model and dataset revisions and checksums are in [prepare.py](prepare.py). The [36 sets of activation scales](scales.json) come from the original calibration. Prefill the first 1,008 IDs of the [baseline prompt](../baseline/request.json), then process its last 16 IDs as two independent causal chains. Each row gives twice the maximum absolute input divided by 448 for QKV, attention output, gate/up and down projection respectively. The target uses FP8 linear layers, FP16 KV and FP16 head weights to rescore a 32-token shortlist. The draft uses FP8 projections and BF16 state.

Run the comparison below. Use a fresh output name on each invocation. Raw files under `benchmarks/runs/` include per-request timings and output IDs.

```bash
policies=(original ordered tail fork local adaptive hybrid)
.venv/bin/python -m benchmarks.forktree.benchmark --work "$work" --policies "${policies[@]}" \
  --suite full --out "$work/main.json"
.venv/bin/python -m benchmarks.forktree.report --work "$work" \
  --out "$work/report.json" "$work/main.json"
```

To repeat the measured trials, continue with the same environment. The reference runs alone to avoid competing for memory. The diagnostic reruns the GPU control with a second tree recorded outside the timed benchmark.

```bash
.venv/bin/python -m benchmarks.forktree.benchmark --work "$work" --policies "${policies[@]}" \
  --suite reserve --offset 1 --out "$work/reserve.json"
for offset in 2 4; do
  .venv/bin/python -m benchmarks.forktree.benchmark --work "$work" --policies "${policies[@]}" \
    --suite mix --offset "$offset" --out "$work/repeat-$offset.json"
done
.venv/bin/python -m benchmarks.forktree.benchmark --work "$work" --policies reference \
  --suite full --out "$work/reference.json"
.venv/bin/python -m benchmarks.forktree.benchmark --work "$work" --policies reference \
  --suite reserve --out "$work/reference-reserve.json"
.venv/bin/python -m benchmarks.forktree.report --work "$work" --out "$work/combined.json" \
  "$work/main.json" "$work/repeat-2.json" "$work/repeat-4.json" "$work/reference.json"
.venv/bin/python -m benchmarks.forktree.report --work "$work" \
  --out "$work/reserve-report.json" "$work/reserve.json" "$work/reference-reserve.json"
.venv/bin/python -m benchmarks.forktree.diagnostics.branches --work "$work" \
  --trial "$work/main.json" --out "$work/branches.json"
.venv/bin/python -m benchmarks.forktree.diagnostics.causal --work "$work" \
  --out "$work/causal.json" "$work/main.json" "$work/reserve.json"
```

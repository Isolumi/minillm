# Branch-specific speculative decoding on one RTX 5090

This experiment runs Qwen3-8B at batch one. It leaves [the FP16 server runner](../../minillm/runner.py) unchanged. Every speculative variant uses the same 32 verification slots, including the root, and the same [16-position DFlash checkpoint](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16). Each pass costs one target forward. A matching prompt span can skip the draft forward in every variant.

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

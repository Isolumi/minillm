# Reproduce the single-GPU experiments

Run from the repository root in Bash on an idle RTX 5090. Use the [project environment and pinned Qwen3-8B checkpoint](../../README.md#run), CUDA 13 with `nvcc`, and an SM120a build. Treat each output path as a new trial. Raw replies, fitted tensors and binaries belong under the ignored `benchmarks/runs/` directory.

## Check the frozen comparison

From the repository root, recompute the primary rates without a GPU or a model download. The first command needs only Python. The other two use NumPy.

```bash
samples=benchmarks/nvfp4/evidence/samples.json
python3 benchmarks/nvfp4/comparison/samples.py "$samples"
.venv/bin/python -m benchmarks.nvfp4.comparison.audit "$samples"
.venv/bin/python -m benchmarks.nvfp4.comparison.mix "$samples"
```

Compare those outputs with [the paired analysis](evidence/analysis.json) and [the workload mix check](evidence/mix.json). Within each request, equal answer numbers mean identical token IDs and the same stop. The FP16 response is always number zero. Each request starts its own numbering. The public samples let you check the arithmetic and intervals. To grade the text again, regenerate the replies locally.

To repeat MiniLLM's primary run after [setup](#prepare-a-local-server), stop the server and use the same working directories as the setup script. Each process writes a new result file.

```bash
fork=${MINILLM_FORK_WORK:-benchmarks/runs/forktree}
tree=${MINILLM_PCTREE_WORK:-benchmarks/runs/pctree}
work=${MINILLM_NVFP4_WORK:-benchmarks/runs/nvfp4}
export PYTHONPATH="$fork/deps:$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false MINILLM_PCTREE_WORK="$tree" MINILLM_NVFP4_WORK="$work"
paths=(--model "${MINILLM_MODEL_PATH:-models/qwen3-8b}" --fork "$fork" --pctree "$tree" --work "$work")
trial=$(mktemp -d "$work/validation-XXXXXXXX")
for launch in 1 2; do
    .venv/bin/python -m benchmarks.nvfp4.benchmark "${paths[@]}" \
        --policies prompt_tiles4 --suite fresh --out "$trial/launch-$launch.json"
done
.venv/bin/python -m benchmarks.nvfp4.causal "${paths[@]}" \
    --policy prompt_tiles4 "$trial/launch-1.json" --out "$trial/causal.json"
```

For the full comparison, follow the [launch order](holdout.json) instead of running MiniLLM twice in succession. Start with MiniLLM, run the eight competitors, then reverse the order. Use each engine's frozen settings and give every engine the same three groups, `fresh_instructions`, `fresh_math` and `extra_math`. [Grade the results separately](#grade-separately). Keep the other benchmarks outside the timed comparison. Once you’ve used these prompts to guide a change, a new independent test needs new prompts.

For the later WikiText comparison, see the [evaluation method](../quality5090/METHOD.md). The [supplementary scores](../quality5090/README.md) use the same frozen generation timings. The extra instrumentation runs separately.

## Prepare a local server

For just the accelerated server, use the [setup script](../../scripts/prepare_5090.sh). Start from the pinned Qwen checkpoint and project environment. Run the GPU stages with the server stopped.

```bash
bash scripts/prepare_5090.sh
MINILLM_BACKEND=nvfp4 .venv/bin/python main.py
```

The script accepts one stage name per invocation. With no arguments it runs the first four in order.

| Stage | Work |
| --- | --- |
| `fetch` | Download and verify the pinned draft models and datasets. Install PyArrow into the local benchmark dependencies if necessary. |
| `build` | Compile the SM120a libraries. Repeat this stage after CUDA source changes. |
| `fit` | Collect development replies, calibrate Qwen's projections, prepare DSpine and fit the draft corrections and mask embeddings on 2,000 training prompts. |
| `check` | Warm the benchmark decoder, then time three replies to the Toronto question. |
| `fixed` or `dual` | Fit an optional three-bit MLP with [one or two tables](diagnostics/three.md). Run this after the four-bit fit. |

The 2,000 training requests produced about 11 GiB of traces here. Keep those traces to reproduce the fits. The fitted weights, binaries and traces live under `benchmarks/runs/{forktree,pctree,nvfp4}`. Override those paths with `MINILLM_FORK_WORK`, `MINILLM_PCTREE_WORK` and `MINILLM_NVFP4_WORK` for both setup and serving. The fit stage reuses completed files. For a clean rebuild choose new directories.

The remaining sections show how to repeat individual steps, test the numerical changes and compare other engines. Use separate result paths for new trials.

## Fit once

Start with the [DFlash setup](../forktree/README.md#reproduce) through its first test command. It supplies `forktree.so`, the pinned data and PyArrow. The FP8 target uses the existing [activation scales](../forktree/scales.json).

```bash
fork=benchmarks/runs/forktree
tree=benchmarks/runs/pctree
work=benchmarks/runs/nvfp4
py=.venv/bin/python
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PYTHONPATH="$PWD/$fork/deps:$PWD"
export MINILLM_FORK_WORK="$PWD/$fork" MINILLM_PCTREE_WORK="$PWD/$tree"
export MINILLM_NVFP4_WORK="$PWD/$work"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$py" -m benchmarks.pctree.prepare --work "$tree"
bash benchmarks/pctree/build.sh "$tree"
bash benchmarks/nvfp4/build.sh "$work"
"$py" -m pytest -q tests/test_nvfp4.py tests/test_nvfp4_comparison.py
paths=(--fork "$fork" --pctree "$tree" --work "$work")
run=("$py" -m benchmarks.nvfp4.benchmark "${paths[@]}")
"${run[@]}" --suite dev --policies compact --out "$work/dev.json"
"$py" -m benchmarks.nvfp4.calibration "${paths[@]}" --dev "$work/dev.json"
```

The calibration script checks the input IDs and the digest of 60 development continuations. It writes one file for each of Qwen's 36 layers and a separate reduced projection for the output shortlist. Use `--head-only` to add that projection to a previously fitted verifier. The remaining 20 development prompts are available for diagnostics. No measured prompt contributes to the fit.

## Isolate verifier and draft costs

The smallest useful comparison is the fourth command below. It runs the same 320 prompts on both configurations. The full set adds short replies, further quality checks and reserve prompts. Rotate the starting policy on every request. Launch each process separately so that the GPU has no competing model.

```bash
"${run[@]}" --suite full --policies compact both4 --out "$work/pair-full.json"
"${run[@]}" --suite reserve --offset 1 --policies compact both4 --out "$work/pair-reserve.json"
"${run[@]}" --suite mix --offset 1 --policies compact draft4 target4 both4 --out "$work/ablation.json"
"${run[@]}" --suite mix --offset 1 --policies compact both4 --out "$work/pair-repeat.json"
for suite in full reserve fresh; do
  "$py" -m benchmarks.forktree.benchmark --work "$fork" --suite "$suite" \
      --policies reference --out "$work/fp16-$suite.json"
done
"$py" -m benchmarks.nvfp4.report --fork "$fork" --out "$work/results.json" \
    "$work/pair-full.json" "$work/ablation.json" "$work/pair-repeat.json" \
    "$work/pair-reserve.json" "$work/fp16-full.json" "$work/fp16-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --out "$work/causal.json" \
    "$work/pair-full.json" "$work/pair-reserve.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --out "$work/profile.json" "$work/pair-full.json"
"$py" -m benchmarks.nvfp4.phases "${paths[@]}" --out "$work/phases.json" "$work/pair-full.json"
```

The report compares the control's replies **and accepted paths** with their [archived signatures](control.json). The causal check replays every decision in contiguous order without proposals, including stop tokens. The profiler checks a separate replay against the timed output before attributing CUDA kernels to phases. The `phases` command uses CUDA events in a second replay of all passes, so the sampled profile can be checked against the entire workload.

In the sampled trace, `total` counts time with at least one kernel running. It excludes CPU work and gaps. When a dependent kernel starts early, the preceding kernel gets credit for their shared interval. The later kernel gets only the time it adds. This convention keeps the phase breakdown additive. The sum of all raw kernel durations is `kernel_sum`, and `overlap` is the difference between the two totals.

## Time the follow-up changes

`stream4` preserves the decisions and accepted paths of `both4`. The other three change either the output shortlist or the floating-point reduction order. Measure their task scores independently. These runs share read-only weights and alternate requests on one stream.

```bash
layers=(stream4 rank4 tiled4 bucket4)
"${run[@]}" --suite full --policies "${layers[@]}" --out "$work/layers-full.json"
"${run[@]}" --suite reserve --offset 1 --policies "${layers[@]}" --out "$work/layers-reserve.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --policies rank4 bucket4 \
    --out "$work/layer-prof.json" "$work/layers-full.json"
"${run[@]}" --suite mix --offset 1 --policies bucket4 tiled4 rank4 stream4 \
    --out "$work/layers-repeat.json"
```

## Separate acceptance from verification cost

Fit the two draft projections on the same 60 development prompts. The smaller DSpark projection uses 1,280 of the 2,048 fitted directions. The [DSpine checkpoint](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16/tree/bdf1fb7373e72ef19139f66b4b259b9cac49bee6) supplies the five draft layers and the learned connections between adjacent guesses. We extrapolate it to 31 future positions. All three runs use 32 verification slots and the same Qwen output head. `quick4` uses DSpark. `spine4` and `adaptive4` share the DSpine weights. Only the rule for spending 31 guesses changes between the latter two.

```bash
.venv/bin/hf download tencent/Qwen3-8B-DSpine-b16 \
    --revision bdf1fb7373e72ef19139f66b4b259b9cac49bee6 \
    --local-dir "$work/spine" --include config.json --include model.safetensors
"$py" -m benchmarks.nvfp4.draft_basis "${paths[@]}" --out "$work/draft.safetensors"
"$py" -m benchmarks.nvfp4.spine_basis "${paths[@]}" --out "$work/spine.safetensors"
export MINILLM_NVFP4_WORK="$work" MINILLM_PCTREE_WORK="$tree"
"$py" -m pytest -q tests/test_nvfp4*.py
"$py" -m benchmarks.nvfp4.check_prefill "${paths[@]}" --policy adaptive4 --out "$work/cache-check.json"
"${run[@]}" --suite full --policies adaptive4 spine4 quick4 --out "$work/primary.json"
"${run[@]}" --suite reserve --offset 1 --policies adaptive4 spine4 quick4 --out "$work/reserve.json"
"${run[@]}" --suite mix --offset 1 --policies quick4 spine4 adaptive4 --out "$work/repeat.json"
for probe in profile phases; do
    "$py" -m "benchmarks.nvfp4.$probe" "${paths[@]}" "$work/primary.json" \
        --policies adaptive4 spine4 quick4 --out "$work/$probe-final.json"
done
```

The benchmark times each whole request. The two profilers rerun those decisions separately. Use the wall times in the benchmark to report speed. The phase replay covers every pass. The kernel trace samples windows of eight passes. The [causal replay](causal.py) checks stop decisions too.

Each paired comparison in the [step report](report.py) includes four `factors` whose product recovers the measured tokens/s ratio. `progress` measures the gain in decisions per pass. `pass_cost` divides the original decode pass time by the new one. `decode_share` accounts for prefill taking a different fraction of wall time. `visible_per_decision` accounts for capped replies, which have a prefill token and no sampled stop. A factor above one helps throughput. These are observed ratios, so changes in the generated text can also affect them.

```bash
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy adaptive4 --out "$work/self-check.json" \
    "$work/primary.json" "$work/reserve.json"
"$py" -m benchmarks.nvfp4.diagnostics.widths "${paths[@]}" --out "$work/widths.json"
for name in quick4 spine4 adaptive4; do
    "$py" -m benchmarks.nvfp4.diagnostics.trees "${paths[@]}" --policy "$name" \
        --suite mix --out "$work/slots-$name.json"
done
for name in quick4 spine4; do
    "$py" -m benchmarks.nvfp4.headroom "${paths[@]}" "$work/primary.json" --policy "$name" \
        --widths "$work/widths.json" --paths "$work/$name-paths.json" --out "$work/$name-room.json"
done
"$py" -m benchmarks.nvfp4.diagnostics.routing --trial "$work/primary.json" \
    --widths "$work/widths.json" --out "$work/routing.json" \
    "$work/quick4-paths.json" "$work/spine4-paths.json"
```

The `confidence`, `density`, `footprint`, `prompt` and `loopback` diagnostics take `--policy`. Use `--policy adaptive4` when checking the adaptive run. For example, replay the same requests through the local HTTP handler and check their replies and pass boundaries.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.loopback "${paths[@]}" --policy adaptive4 \
    --trial "$work/primary.json" --out "$work/http.json"
```

The [live width comparison](diagnostics/trees.py) changes the number of verifier slots. Each width uses [its own projection settings](diagnostics/rows.cu). At 48 and 64 slots, the attention output and MLP down projections accumulate 32 output channels in the same block. Up to two output fragments per warp share the work of reducing across the input dimension. The addition order stays fixed.

The approximate output head always projects 32 rows at a time, padding the final group if necessary. Changing this matrix shape can change rounding, the shortlist and eventually the reply. We charge the padding to the wider and narrower runs. The fixed-prefix check compares hidden states, shortlist inputs, IDs and cache entries. The live run also checks full replies, stops and the original 32-slot pass boundaries.

[Headroom](headroom.py) records what the draft would have proposed after **every** output prefix. It checks the 32-slot trace against every measured pass. A wider tree may leave a different prefix for the following pass. [Width pricing](diagnostics/prices.py) uses measured verification times at each cache length. [Recovery](diagnostics/recovery.py) asks what happens if we correctly add one more draft token at a given fraction of misses. It follows the resulting prefixes all the way to the stop or token limit. The reported break-even cost is the extra time we could spend on **each new pass** before losing the gain. The recovery and routing estimates assume access to information unavailable at generation time. Keep them separate from live throughput.

### Change only which 31 guesses get verified

Each of these three runs uses the same DSpine weights, 128 candidates per depth, 32 verification slots and prompt-copy rule. The [planner](prices.cu) attaches a cost to each proposed child. The [tree search](../pctree/frontier.cu) repeatedly adds the cheapest remaining prefix. Changing this order can change the accepted path. Every final token and stop must still match.

```bash
for offset in 0 1; do
    "${run[@]}" --suite mix --policies spine4 fixed4 adaptive4 --offset "$offset" \
        --out "$work/prices-$offset.json"
done
```

`spine4` uses the negative log probability of each child over the shortlist at temperature 1.4. Write that cost as the sum of the best child's negative log probability and the gap from the best logit. `fixed4` uses temperature 1.65, multiplies the gap by 1.15 and adds 0.12 per level. This changes the tradeoff between extending a path and covering its siblings.

`adaptive4` starts each request with that fixed rule. The previous commit supplies the number of decisions, including the last target decision. Passes of up to eight decisions select one set of costs. A longer pass chooses another with separate parameters at the root, depths 1–3 and depths 4+. The [tables](spine.py) also adjust the strength of the parent-conditioned term. The verifier can still choose any output ID.

We selected the rules by replaying development drafts. Minimize estimated total decode time on the 60 fit prompts, using each request's original mean pass time and walking the new pass boundaries. The 20 other development prompts provide a first check. The live runs include the cost of making the choice. The width replay above uses the history-independent `spine4` control because a different width can change the previous commit length.

### Keep the same token decisions and reduce work per pass

Compare each adjacent pair on the same requests. The planner, number of verification slots and calibrated weights are fixed. Check every emitted ID, stop ID, number of tokens committed per pass and prompt-copy decision.

```bash
for offset in 0 2; do
    "${run[@]}" --suite mix --policies adaptive4 fused_draft4 packed4 lean4 \
        --offset "$offset" --out "$work/lean-$offset.json"
done
for offset in 0 1; do
    "${run[@]}" --suite mix --policies lean4 stripe4 ahead4 \
        --offset "$offset" --out "$work/ahead-$offset.json"
    "${run[@]}" --suite mix --policies ahead4 rotary4 prefix4 \
        --offset "$offset" --out "$work/prefix-$offset.json"
done
"$py" -m benchmarks.nvfp4.diagnostics.frontier "${paths[@]}" --policy prefix4 \
    --out "$work/prefix-frontier.json" "$work/prefix-0.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --policies prefix4 \
    --out "$work/prefix-profile.json" -- "$work/prefix-0.json"
"$py" -m benchmarks.nvfp4.bandwidth "${paths[@]}" --policy prefix4 --out "$work/prefix-bw.json"
"$py" -m benchmarks.nvfp4.diagnostics.reuse "${paths[@]}" \
    --bandwidth "$work/prefix-bw.json" --out "$work/prefix-reuse.json"
```

The [adaptive replay](diagnostics/frontier.py) records all three pricing choices after every output prefix. It checks the 32-slot timeline against each live pass, including prompt copies. For a missed continuation, it finds the correct child under the **matched parent** and asks whether 16 or 32 more slots would include it. An ID can also be missing from the 128 candidates or from the entire draft vocabulary.

The `one_more` estimates ask what would happen if we recovered one additional token on a fraction of those misses. After each change, the replay follows the new prefix and chooses the pricing rule from the new pass length. It holds each request's mean time per pass fixed. The break-even column gives the extra time each new pass could cost before losing the gain. This is a budget for an experiment. Only live runs measure its actual speed.

**Can a longer pass waste work?** Suppose two passes advance two tokens and then six. Advancing three on the first pass still takes two calls if the next pass advances five. It can even take three calls if the new starting position is harder to predict. The `one_boundary` counts change one miss at a time and report how often the remaining call count falls, stays flat or rises. The effects overlap and cannot be added to estimate a speedup.

The `hindsight` rows test how much the choice of starting position matters. At every prefix and previous length class, work backward from the end of the reply. Try keeping the whole pass or stopping earlier on the same verified path. Charge one call plus the best remaining cost from that new prefix and class. A separate check lets us pick any of the three price schedules. Both use future answers and only measure opportunity in this specific planner, which has no recycled pair hints.

- `fused_draft4` combines the attention residual with RMSNorm, packs the output of SwiGLU directly into the down projection and adds the MLP residual when computing [DSpine's normalized features](spine.py). The residual stream still rounds to BF16 at the same points. The draft and target use different activation scale rules.
- `packed4` also checks the [weight scale bytes](matrix.py) before graph capture. If the first two bits of **every** scale in a matrix are `01`, store only the other six. A pair of tiles takes 96 bytes of scale data in place of 128. The [load routine](scale_bits.cuh) restores the original E4M3 bits in registers. A single outlier keeps the entire matrix in the ordinary format. This changes neither the four-bit weights nor the values used by the tensor cores.
- `lean4` also shares the [last attention tiles](verify.cuh) when the first node is an ancestor of the second. Both queries can read the longer path. A separate mask still stops the earlier query at its own position. Siblings take separate paths through the branch. The two nodes can also share the tiles in contiguous causal replay.
- `stripe4` changes the physical order of [down projection tiles](matrix.py) in the 30 layers whose scales fit in six bits. All 128 blocks work on the same range of input channels at once. Keep the next 16 tiles per block close together in memory, with their corresponding scale data in the same order. Each block still accumulates products in the original order.
- `ahead4` starts fetching 4 MiB of gate and up weights during the preceding RMSNorm. The [CUDA kernel](matrix.cu) issues an L2 prefetch hint for the first 16 KiB of 128 tiles in each matrix. Check the full pass time because prefetch can move some work into the normalization kernel. The hardware can ignore the hint without affecting correctness.
- `rotary4` uses one warp per 128-element head and groups 16 warps per block. For each query and key, [the kernel](rotary.cuh) exchanges the two halves of the normalized head between lanes. Siblings can share a rotation angle while writing to separate physical KV slots.
- `prefix4` separates the [attention loop](verify.cuh) over shared history from the branch-dependent tail. When both the current tile and the prefetched tile are fully inside the committed prefix, all 16 positions are visible. At the tail, the warp looks up physical cache rows together and shares them between lanes. The causal order, masks and reduction order stay fixed.

The bandwidth diagnostic reports the storage of the weights and scales that each kernel reads. Some matrices can use the short form while others require full bytes. The address reuse control keeps one copy of each layout. The second command uses the same per-layer layouts when it varies physical page reuse under identical virtual addresses. Both are isolated tests. Only the interleaved runs measure request throughput.

### Reserve slots for continuations

The verifier can stop as soon as it predicts either end token at a parent. Giving that token its own child slot would compute the prediction *after* the end of the reply. `nonterminal4` assigns those two proposals a score of negative infinity before [the draft](spine.py) normalizes its candidates. This lets the planner spend the slot on another continuation. Qwen's output scores, both stop checks and the length cap stay unchanged.

```bash
for offset in 0 1 2; do
    "${run[@]}" --suite mix --policies compact prefix4 nonterminal4 \
        --offset "$offset" --out "$work/stops-$offset.json"
done
"$py" -m benchmarks.nvfp4.report --fork "$fork" --steps prefix4 nonterminal4 \
    --out "$work/stops.json" "$work"/stops-{0,1,2}.json
```

Check the returned IDs, terminal IDs and total pass counts. Pass boundaries can change even when all the replies agree.

### Stream the draft MLP

`draft_mlp4` applies the same six-bit scale check, down projection layout and gate prefetch to DSpine's five feed-forward layers. The [draft kernels](matrix.cu) retain BF16 residual rounding and use the original single activation scale estimate. Each matrix can fall back independently when its scales need the full byte. Compare this change with `nonterminal4` and check that the sequence of pass lengths also matches.

```bash
"${run[@]}" --suite mix --policies nonterminal4 draft_mlp4 --out "$work/draft-mlp.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --policies draft_mlp4 \
    --out "$work/draft-mlp-profile.json" -- "$work/draft-mlp.json"
```

### Teach the draft which continuations the verifier accepts

`bridge4` changes just DSpine's five write matrices and its shared gate bias. The [trainer](bridge/fit.py) fits corrections to the pinned draft and folds them into the BF16 weights before graph capture. The [scorer](spine.py) rebuilds the affected receiver table once. The verifier, shortlist size, number of guesses and inference kernels stay fixed. Measure both decisions per pass and milliseconds per pass.

Download the two **training** splits below. The [collector](bridge/data.py) reads only questions and instructions. It checks the file hashes, removes duplicate prompts and excludes all formatted IFEval and GSM8K evaluation inputs, including the held-out ones. Seed 82452 fixes a mix of two instruction prompts and three math problems per five requests. The first experiment used 600 prompts for two epochs. To reproduce the larger fit, use the settings below. Choose one fit per work directory. The benchmark records the selected checkpoint's SHA-256 digest.

```bash
train=$work/train
count=2000
epochs=3
.venv/bin/hf download allenai/tulu-3-sft-personas-instruction-following \
    --repo-type dataset --revision fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e \
    data/train-00000-of-00001.parquet --local-dir "$train/instructions"
.venv/bin/hf download openai/gsm8k \
    --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866 \
    main/train-00000-of-00001.parquet --local-dir "$train/math"
"$py" -m benchmarks.nvfp4.bridge.data "${paths[@]}" --data "$train" \
    --count "$count" --out "$work/traces-$count"
"$py" -m benchmarks.nvfp4.bridge.fit --work "$work" --data "$work/traces-$count" \
    --epochs "$epochs" --rate 0.000025 --decay 0.06 --out "$work/bridge.safetensors"
"${run[@]}" --suite mix --policies compact draft_mlp4 bridge4 --out "$work/fit.json"
"$py" -m benchmarks.nvfp4.report --fork "$fork" --steps draft_mlp4 bridge4 \
    --out "$work/fit-report.json" "$work/fit.json"
```

`lean4` generates up to 320 tokens per training prompt. The collector stores its committed KV entries, the chosen tokens and each pass boundary. At each boundary, [construct a batch](bridge/prefixes.py) with the current token, up to 15 prediction slots and only the prefix already committed at that point. For the final parent-conditioned prediction, training supplies the observed predecessor. Live search scores competing predecessors.

On this 5090 the 2,000 training requests produced 58,364 pass boundaries. The third epoch won on development loss. The resulting `bridge.safetensors` SHA-256 was `465dd6ddc9deec24eb5a12915aaeec619fec452ce3fea20db93053d0789ac9c8`. Compare the learned tensors if checkpoint serialization differs.

The [training model](bridge/model.py) uses the four-bit products in the forward pass and a straight-through gradient through the frozen products. The loss gives more weight to positions reached before the pass ended and an extra 36% to its last decision. Later labels get 12% weight. All weights decay with prediction distance. Select the epoch with the lowest mean cross entropy on reached decisions from 80 development prompts, capped at 512 tokens. Those prompts do not contribute gradients. The adjacent `bridge.json` records the input and checkpoint digests, schedule and development losses. Check full token and stop agreement with `draft_mlp4` separately from pass boundaries, which should change.

### Prefetch the attention output weights

While [rotating the queries and keys](rotary.cuh), `preview4` asks L2 for the first MiB of each layer's output projection. The next operation computes attention. That gives the GPU time to start the reads before the projection consumes the weights. Single-use lines get low retention priority. The projection still loads the same weights if the GPU ignores the hint.

```bash
"${run[@]}" --suite mix --policies bridge4 preview4 --offset 1 --out "$work/preview.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --policies preview4 \
    --out "$work/preview-profile.json" -- "$work/preview.json"
```

Compare the time for the entire pass. Measuring rotary alone charges the cost of issuing the hint and misses any benefit to the next projection.

### Fetch QKV scale factors during RMSNorm

`qkv4` also asks for the first 1,152 KiB of [QKV weight scales](matrix.cu) during the residual addition and RMSNorm at the start of layers 2–36. This covers all the six-bit scales for one layer, or the same number of bytes from its eight-bit fallback. The first layer has no preceding residual addition. The arithmetic, tensor layout and draft are unchanged.

```bash
"${run[@]}" --suite mix --policies preview4 qkv4 --offset 1 --out "$work/qkv.json"
"${run[@]}" --suite mix --policies qkv4 preview4 --offset 1 --out "$work/qkv-repeat.json"
```

Check the visible tokens, stop IDs, pass lengths and prompt lookups for each request before comparing times.

### Pick prefill kernels for longer prompts

`extended4` adds [cuBLASLt tile choices](prompt_plans.py) between 193 and 1,151 input tokens. Startup checks each planned FP8 projection against the usual FP32 result on a generated input. Shapes without an exact match use the default product. When both policies run together, `qkv4` can only use the original plans through 192 tokens.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.prompts "${paths[@]}" --out "$work/lengths.json"
"${run[@]}" --suite mix --policies extended4 qkv4 --offset 1 --out "$work/extended.json"
```

The [length sweep](diagnostics/prompts.py) repeats a fixed sequence of IDs. It compares the first token and every written KV entry at all 959 lengths. It then alternates order across ten timed pairs at 36 lengths, including the default path at 242. Report the median time at each length separately from the complete request benchmark. Only three of the 320 requests have more than 192 input tokens.

### Reuse predictions from the previous tree

`recycle4` uses the same 32-slot verifier as `qkv4`. Each row Qwen checks supplies a pair of IDs, the token at that node and Qwen's prediction after it. Even a rejected branch can provide a useful hint. The [planner](prices.cu) keeps just the last tree's pairs on the GPU, costing 256 bytes per active request. When the same pair appears in the next draft, the planner adds 3 to its score before applying the temperature. Duplicate hints count once. The first draft ignores the previous request, and prompt-copy padding contributes no hints.

Qwen still chooses every token. Check all visible token IDs and stop decisions against `qkv4`. Different pass boundaries are expected. Compare both time per pass and time to finish the reply.

```bash
"${run[@]}" --suite mix --policies recycle4 qkv4 --out "$work/recycle.json"
"${run[@]}" --suite reserve --policies qkv4 recycle4 --offset 1 --out "$work/recycle-reserve.json"
```

The idea is related to [Token Recycling](https://arxiv.org/abs/2408.08696). Here the pairs adjust the order of DSpine's existing candidates. Continue using `qkv4` for offline replay tools that model only the previous pass length. A different tree changes the predictions available for reuse.

### Separate scoring from search

`parallel4` uses the same costs as `recycle4`. DSpine already scores adjacent candidates in parallel. One warp per possible parent can apply the hints and normalize those scores before the search starts. The [planner](prices.cu) saves the cost common to all children and each child's gap from the best score in a 2,047,488-byte scratch buffer. The remaining serial search adds the path-dependent terms in the original order. Check the complete tree in the GPU tests and require identical pass lengths, copy decisions, replies and stops in the timed runs.

```bash
"${run[@]}" --suite mix --policies parallel4 recycle4 qkv4 --offset 2 --out "$work/parallel.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --policies parallel4 recycle4 qkv4 \
    --out "$work/parallel-profile.json" -- "$work/parallel.json"
"$py" -m benchmarks.nvfp4.diagnostics.recycling "${paths[@]}" --policy parallel4 \
    --out "$work/reuse-pairs.json" "$work/parallel.json"
```

The [replay](diagnostics/recycling.py) holds the starting position and the previous tree fixed at each real pass. It counts decisions using no hints, only committed nodes, only discarded nodes, or all nodes. Only the last version feeds the verifier. Check the recorded stop, output IDs and length at every pass. The other three counts isolate which hints helped at those positions. Use the live comparison against `qkv4` to measure the effect on the full request.

The `by_token_source` breakdown asks where the actual tree ran out of useful predictions. For each verified token, check whether its ID appeared earlier in the reply, only in the prompt, or nowhere in this request. Exclude prompt lookups and the final target decision at a stop, output cap or full 32-slot tree. Each eligible token is either an accepted draft or the first miss.

For a miss, check Qwen's choice against the draft vocabulary, then the shortlist for that depth, then its rank under the verified parent. `outside_shortlist` counts only IDs in the vocabulary. `no_children_rank_1` means the right token ranked first but the tree allocated no child to that parent. These counts explain what happened on the recorded path. Only a new run can show how many passes a different allocation saves.

### Lower precision in the draft bridge

`fp8_bridge4` tests the read and write projections in each of DSpine's five layers. The [bridge](spine.py) packs their fitted weights once. The existing normalization and message kernels write E4M3 inputs for the two products. A normalized coordinate is at most 64 in magnitude, so the first product can scale its input by four and compensate in the weight scale. The second input saturates at ±448. The middle gate product and the final state used for edge scoring stay in BF16.

Use the **same fit** in both runs. Compare pass counts and time per pass separately, then check that every returned ID and stop agrees with `parallel4`.

```bash
"${run[@]}" --suite mix --policies parallel4 fp8_bridge4 --out "$work/read-write.json"
"${run[@]}" --suite reserve --policies fp8_bridge4 parallel4 --out "$work/read-write-reserve.json"
```

### Capture prefill without padding

`prompt_graph4` keeps the decoder and the draft fit from `fp8_bridge4`. It captures [one prefill graph per input length](prefill.py) from 16 through 192 tokens. Other lengths still take the ordinary FP8 path. The captured kernels combine each residual update with RMSNorm and packing for the next product. The final update has no next product. That removes 71 launches while keeping the reduction order and FP16 rounding boundaries. Padding to a few shared shapes changed some KV entries in the development trials.

```bash
"$py" -m benchmarks.nvfp4.check_prefill "${paths[@]}" --policy prompt_graph4 \
    --out "$work/check-graphs.json"
"${run[@]}" --suite mix --policies fp8_bridge4 prompt_graph4 --out "$work/graphs.json"
"${run[@]}" --suite reserve --offset 1 --policies fp8_bridge4 prompt_graph4 \
    --out "$work/graphs-reserve.json"
```

Check all stored KV values against the FP8 control, then compare first-token times, full replies, stop IDs and pass lengths across the two policies. Each request fills an empty logical cache.

Warm the largest input once and capture the exact shapes in descending order. Queue the [CUDA graph uploads](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__GRAPH.html) on the capture stream after all captures. Then replay the first uploaded graph once. The graphs share a memory pool, so run one at a time and read its token before replaying another graph. The [setup measurements](diagnostics/README.md#memory-and-prefill) include this cost.

**Compare startup changes in separate processes.** On this RTX 5090, leaving the first uploaded prompt graph unexecuted added about 130 µs to each later decode pass, even for other prompt lengths. Running that graph once restored the faster timing across the process. Moving a different length to the front moved the effect with it. Interleaving both startup paths inside one process hid the difference. A [standalone CUDA test](diagnostics/README.md#can-a-prompt-graph-slow-down-decode) checks this effect without loading the model.

In each fused graph, layer 36 writes the full prompt KV cache. Only the final query reads that cache. Its output passes through the attention output projection, residual connections and MLP. The draft already has all its features from earlier layers. The full-row path remains the control. Check the first token as well as KV because a different reduction order could change a close decision.

### Cache first-layer QKV for each token

Before layer 1 attends to the prefix, its RMSNorm and QKV matrix product depend only on the token ID. [Build one table](first.py) each for the verifier and draft using the same calibrated 32-row kernels as decode. Keep the target rows in FP16 and the draft rows in BF16, including its usual rounding. An indexed read retrieves the residual and its unrotated QKV. Position, attention and every later layer still run on the current sequence.

This costs `2 × 151,936 × 6,144 × 2` bytes, or 3.48 GiB, plus a one-time build before warmup. No request data enters either table. The tables are rebuilt from the loaded weights on each launch. Use `prompt_graph4` to recover the memory. Both policies use the same FP8 prefill.

```bash
"${run[@]}" --suite mix --policies prompt_graph4 token_table4 --out "$work/table.json"
"${run[@]}" --suite reserve --offset 1 --policies prompt_graph4 token_table4 \
    --out "$work/table-reserve.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" "$work/table.json" \
    --policies token_table4 prompt_graph4 --out "$work/table-profile.json"
```

Match the token IDs, stops, accepted path lengths and lookup rounds per request. Charge the gather to the layer overhead when profiling. With tables, only 35 target QKV matrices and four draft QKV matrices stream per pass.

### Specialize the mask embeddings by draft position

The draft starts each pass with one known token and 31 unknown positions. Normally they all use the same mask embedding. `mask4` lets the draft learn a different input at each distance from the known token. Repeat the 2,000-prompt bridge fit with the **same traces** and turn on `--learn-masks`. Training uses blocks of 16, so only the first 15 masks receive gradients. The other 16 keep their original values.

```bash
"$py" -m benchmarks.nvfp4.bridge.fit --work "$work" --data "$work/traces-2000" \
    --epochs 3 --rate 0.000025 --decay 0.06 --learn-masks --out "$work/masks.safetensors"
"${run[@]}" --suite mix --policies token_table4 mask4 --out "$work/mask.json"
"${run[@]}" --suite reserve --offset 1 --policies token_table4 mask4 \
    --out "$work/mask-reserve.json"
```

Keep both fit files in the work directory. `mask4` uses the jointly fitted writes, bias and masks in `masks.safetensors`. The control uses `bridge.safetensors`. Compute first-layer QKV for the fixed masks once at load time and refresh only the known token's row each pass. Rotary positions and attention still run on every pass. Compare pass counts to isolate acceptance, then check latency and every output and stop ID.

### Change the competition for draft slots

DSpine uses a fast projection to propose IDs, then scores them again with the actual parent. A 128-candidate shortlist can miss a useful child if too many strong tokens fall in the same bucket. Keep the number of candidates, the tree size and every numerical choice in Qwen fixed. Compare two ways of dividing up the same ordered vocabulary.

| Policy | Buckets | IDs per bucket | Total IDs per depth |
| --- | ---: | ---: | ---: |
| `mask4` | 64 | 2 | 128 |
| `pool4` | 8 | 16 | 128 |

The [CUDA selector](pool.cuh) finds the maximum in each of 16 disjoint partitions. At least 16 candidates score as highly as the lowest of those maxima. It can safely drop everything below that threshold. If more than 256 candidates survive, it selects directly from all 12,288 scores in the bucket. Both paths break BF16 ties by the original index. The procedure is exact **within each bucket**. This remains an approximate draft shortlist.

```bash
"${run[@]}" --suite mix --policies mask4 pool4 --out "$work/pools.json"
"${run[@]}" --suite reserve --offset 1 --policies mask4 pool4 \
    --out "$work/pools-reserve.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --policies pool4 mask4 \
    --out "$work/pools-profile.json" -- "$work/pools.json"
```

Check the count of passes and time per pass independently. Verify identical replies and stops. Different proposals can change how many tokens the verifier accepts at a time.

### Overlap the verifier's weight reads

`staged4` keeps the `pool4` draft, tree, weight values, reductions and prompt path. It changes the scheduling and memory layout of the 32-row verifier. Rebuild the [native kernels](build.sh) in the same work directory before running it.

The [launch wrapper](staged.cuh) uses [CUDA programmatic dependent launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html). Once each producer block reaches its trigger, the GPU can start the next kernel. For example, the gate and up projection can read its first tile of weights while RMSNorm finishes packing the activations. It must wait for the preceding grid before using those activations. The runtime can also serialize the two launches.

During RMSNorm, 32 blocks request the first 8 MiB of gate and up weights. Each block requests four 64 KiB chunks for the four-bit MLP or eight 32 KiB chunks for a [three-bit MLP](diagnostics/three.md). These are cache hints. Timing the whole request tells us how much they help.

At load time, [`stripe_mlp`](matrix.py) places the two 16-column tiles a block reads next to each other, with the [kernel](staged.cuh) stepping through 32 input tiles at a time for gate and up, or eight for down. Only matrix views with six-bit scales use this layout. The other views keep their original bytes. A change to tile indexing can change register allocation even when the loaded bytes are identical. Check the two compiled kernels with `cuobjdump -res-usage "$work/nvfp4.so" | c++filt | grep -A1 StripedMLP`.

Keep an ordinary stream dependency between rotation and attention. This ensures every new query and KV entry is ready before attention reads it. Rotation requests the first MiB of output projection weights. Attention requests the next 3 MiB as it combines its partial sums.

```bash
bash benchmarks/nvfp4/build.sh "$work"
MINILLM_NVFP4_WORK="$work" "$py" -m pytest -q tests/test_nvfp4_staged.py
"${run[@]}" --suite mix --policies pool4 staged4 --out "$work/staged.json"
"${run[@]}" --suite reserve --offset 1 --policies staged4 pool4 \
    --out "$work/staged-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy staged4 \
    --out "$work/staged-causal.json" "$work/staged.json" "$work/staged-reserve.json"
"$py" -m benchmarks.nvfp4.profile "${paths[@]}" --policies pool4 staged4 \
    --out "$work/staged-profile.json" -- "$work/staged.json"
```

Require the same draft pass lengths, copy decisions, replies and stops for both policies. The [graph replay test](../../tests/test_nvfp4_staged.py) also overwrites intermediate buffers before replay and compares the bytes with the sequential computation. A stale value can leave the winning token unchanged. Compare pass times with the wall clock. In the profile, `kernel_sum` double-counts any overlap.

### Overlap the draft's weight reads

`staged_draft4` also stages projections in the five DSpine layers. The first QKV projection is already cached. Later QKV projections read a BF16 residual from the bridge. The gate adds the FP16 attention output to the residual before packing. Both keep the draft's original activation scales.

```bash
"${run[@]}" --suite mix --policies staged4 staged_draft4 --out "$work/draft.json"
"${run[@]}" --suite reserve --offset 1 --policies staged_draft4 staged4 \
    --out "$work/draft-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy staged_draft4 \
    --out "$work/draft-causal.json" "$work/draft.json" "$work/draft-reserve.json"
```

Check the same pass lengths, copy decisions, replies and stops as before. The scheduling change can save only a small fraction of the cost of a pass, so compare timings on the same prompts in both launch orders.

### Fuse the DSpine messages

`sender4` builds on `staged_draft4`. At each layer, a proposal position combines its own code with the preceding position's code. The [sender kernel](bridge.cu) reads the two rows, projects them in E4M3, and applies the learned gate. The anchor at row zero receives no message. A second kernel projects each message back to 4,096 numbers and adds it to the residual. The final layer also exposes the query for scoring alternative parents. The separate edge scorer keeps its BF16 weights.

```bash
MINILLM_NVFP4_WORK="$work" "$py" -m pytest -q tests/test_nvfp4_sender.py
"${run[@]}" --suite mix --policies staged_draft4 sender4 --out "$work/sender.json"
"${run[@]}" --suite reserve --offset 1 --policies sender4 staged_draft4 \
    --out "$work/sender-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy sender4 \
    --out "$work/sender-causal.json" "$work/sender.json" "$work/sender-reserve.json"
```

Changing draft precision can change the proposed tokens and pass boundaries. Check complete replies and stops against `staged_draft4`, then check each decision against the same quantized Qwen verifier on the contiguous prefix. Agreement with the FP16 reference is a separate measurement.

### Reuse the tree across attention layers

`paired4` changes only how Qwen reads the same tree. Two consecutive slots can belong to different branches. A query at a parent and a query at its descendant can share every key and value tile, since the parent masks the extra positions. The [planner](verify.cuh) walks the tree backwards, pairing each free slot with its nearest available ancestor. Leftover queries share the committed prefix and each reads its own branch.

The last partial prefix tile and the branch need an address lookup. The planner builds those addresses once for all 36 layers. Every output still goes to its original slot. Test the packed bytes across changed trees and prefix lengths, then compare pass boundaries, copies, replies and stops.

```bash
MINILLM_NVFP4_WORK="$work" "$py" -m pytest -q tests/test_nvfp4_paired.py
"${run[@]}" --suite mix --policies sender4 paired4 --out "$work/paired.json"
"${run[@]}" --suite reserve --offset 1 --policies sender4 paired4 \
    --out "$work/paired-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy paired4 \
    --out "$work/paired-causal.json" "$work/paired.json" "$work/paired-reserve.json"
```

### Fuse the draft attention and input packing

`draft_tiles4` keeps the `paired4` verifier and changes the five DSpine layers. The first layer looks up BF16 queries, keys and values. Later projections produce FP16. [Rotation](rotary.cuh) rounds those values to BF16 before normalizing and rotating the queries and keys.

The draft rows form a single causal chain. Two adjacent queries share KV reads, and eight warps divide the prefix into 16-key tiles. [Attention](verify.cuh) rounds its result to BF16 and packs it for the output projection inside the same kernel. Changing the order of the attention sum can change the proposals. Compare the number of passes as well as their cost and verify all returned tokens.

```bash
MINILLM_NVFP4_WORK="$work" "$py" -m pytest -q tests/test_nvfp4_draft_tiles.py
"${run[@]}" --suite mix --policies paired4 draft_tiles4 --out "$work/tiles.json"
"${run[@]}" --suite reserve --offset 1 --policies paired4 draft_tiles4 \
    --out "$work/tiles-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy draft_tiles4 \
    --out "$work/tiles-causal.json" "$work/tiles.json" "$work/tiles-reserve.json"
```

### Build the draft cache while Qwen scores the tree

The next draft needs five intermediate Qwen states. Once those states exist, computing the ten new KV planes is independent of the LM head. In `concurrent4`, the [verification graph](engine.py) forks before the final normalization. One stream picks the next token for each row. The other [packs the five states directly](staged.cuh), normalizes their projection and writes the draft cache. Commit waits for both streams before copying rows on the accepted path.

Compare against `draft_tiles4`. Require identical token IDs, stops, pass lengths and copy decisions. The [phase timer](phases.py) measures the wait that remains after scoring. The [kernel trace](profile.py) assigns overlapping time to the earlier kernel and records the overlap separately. Neither measure is the sum of the component times in isolation.

```bash
"${run[@]}" --suite mix --policies draft_tiles4 concurrent4 --out "$work/concurrent.json"
"${run[@]}" --suite reserve --offset 1 --policies draft_tiles4 concurrent4 \
    --out "$work/concurrent-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy concurrent4 \
    "$work/concurrent.json" "$work/concurrent-reserve.json" --out "$work/concurrent-check.json"
```

### Schedule the prompt and tune the packed projections

`retimed4` starts building the draft KV as soon as Qwen produces the last required hidden state, after layer 34. The final two layers use separate KV planes. Both streams finish before the engine returns the first token. Only the exact-length prompt graphs use this overlap. Longer prompts keep the serial path.

During decode, the verifier unrolls the compact QKV loop eight times and the draft runs it without unrolling. The draft also packs the four uncached QKV scale arrays when their values fit in six bits. The order of the dot products and the first gate weight load stay the same.

Rebuild the [native kernels](build.sh) before comparing the two schedules. Check the prompt cache after overwriting every entry. Compare pass lengths, copy decisions, token IDs and stops on both suites. The [prompt profiler](diagnostics/prompt.py) charges concurrent GPU time once and reports the amount of overlap separately.

```bash
"$py" -m benchmarks.nvfp4.check_prefill "${paths[@]}" --policy retimed4 \
    --out "$work/retimed-prompt.json"
"${run[@]}" --suite mix --policies concurrent4 retimed4 --out "$work/retimed.json"
"${run[@]}" --suite reserve --offset 1 --policies concurrent4 retimed4 \
    --out "$work/retimed-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy retimed4 \
    "$work/retimed.json" "$work/retimed-reserve.json" --out "$work/retimed-check.json"
```

### Shorten prefill for common prompt lengths

`prompt_tiles4` changes only three FP8 prompt projections. A 32-row Triton tile
can save time on a 64-token prompt and cost time at 48. Use the
[measured ranges](prompt_tiles.py) for each projection. Before capturing the
CUDA graphs, check three Qwen layers at each exact length. A failed FP32
comparison falls back to the original cuBLAS plan. The trial records the
number of selected shapes and a hash of that dispatch table.

The probes cannot prove equality for every input. Compare the first token and
all prompt KV entries, then check complete requests with the same verifier.
Measure time to first token separately from whole-request throughput.

```bash
"$py" -m benchmarks.nvfp4.check_prefill "${paths[@]}" --policy prompt_tiles4 \
    --out "$work/tiles-prompt.json"
"${run[@]}" --suite mix --policies retimed4 prompt_tiles4 --out "$work/tiles.json"
"${run[@]}" --suite reserve --offset 1 --policies retimed4 prompt_tiles4 \
    --out "$work/tiles-reserve.json"
"$py" -m benchmarks.nvfp4.causal "${paths[@]}" --policy prompt_tiles4 \
    "$work/tiles.json" "$work/tiles-reserve.json" --out "$work/tiles-check.json"
```

### How much do verifier precision and the shortlist each buy?

The [verifier comparison](diagnostics/verifier.py) keeps the fitted `sender4` drafter, 32 slots and tree planner. Interleave two choices of decode weights (NVFP4 or FP8) with two ways to choose a token (rescore 256 candidates or multiply by the full FP16 head). Every run in the first command uses the same FP8 prefill and shortlisted first token. The program checks that each request starts with the same token across all four runs.

```bash
compare_body=("$py" -m benchmarks.nvfp4.diagnostics.verifier "${paths[@]}" --suite mix)
"${compare_body[@]}" --out "$work/verifiers.json"
"${compare_body[@]}" --half --out "$work/half-sender.json"
"$py" -m benchmarks.nvfp4.diagnostics.fp16 "${paths[@]}" \
    --replay "$work/half-sender.json" --out "$work/half-replay.json"
```

The separate FP16 run changes prefill too. It uses the original Qwen weights, FP16 KV and a dense output head. Replay those replies as contiguous blocks of 32 and compare them separately with the single-row FP16 reference. Matrix shape and the attention implementation can change close decisions. Report the actual number of passes as well as time per pass, since each verifier can steer generation toward a different reply.

### How often would correcting a missed token save a pass?

[Replay each request](diagnostics/repair.py) and require the original planner to reproduce all accepted lengths, copy decisions, reply tokens and stops. For each eligible miss, an oracle can replace one unused leaf with the known next token. The real verifier checks this new tree and generation resumes from the new boundary, including the changed pair hints. A repair can save a pass, change the next draft or make no difference to total passes.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.repair "${paths[@]}" --policy mask4 \
    --out "$work/repair.json" "$work/mask.json"
```

Two scenarios sample 10% and 25% of eligible misses with one seed. Other rules repair the first draft position, positions 16 and later, the top-ranked continuation, a top-four candidate, any token on or off the 128-token shortlist, or any miss. Another pair of runs separates tokens that occurred in the prompt or the reply so far from tokens that appear for the first time. This distinction uses the missing token ID, including whitespace. It measures how far a perfect choice among earlier tokens could take us.

Each rule adds at most one token per draft. Two additional rules (`top_four_run` and `listed_run`) keep extending the same path while consecutive tokens meet the rank test. After every change Qwen verifies an actual 32-slot tree and decoding continues from the new boundary. Prompt copies, full paths and the final decision stay unchanged. The intervals use 10,000 paired prompt resamples within tasks and keep the seed fixed.

**Only pass counts are measured.** Price them at the original time per pass and prefill cost. The break-even budget is the extra time each resulting pass could take before the original request time wins. Each simulation uses future knowledge, and the gains can overlap.

### Try a prompt

Once the weights and both draft fits are ready, [measure a single request](measure.py) with the same chat template and timer. This command runs locally on one GPU.

```bash
"$py" -m benchmarks.nvfp4.measure "${paths[@]}" --policies compact mask4 \
    --prompt "Which NBA team is based in Toronto?" --limit 2 --repeats 6
```

Each policy gets a warmup. The timed runs rotate which policy goes first. The timer starts with formatted token IDs and ends when generation completes. Throughput counts visible tokens. An end token can take a pass and adds no visible text. Agreement compares the token IDs and stopping decision with the first policy. A two-token cap leaves at most one decode decision, so use a longer answer to measure draft acceptance.

### Run the HTTP server

The [NVFP4 backend](runtime.py) runs `prompt_tiles4` in the existing Responses API. Use the [setup script](#prepare-a-local-server) or follow the manual steps through [the short prefill check](#shorten-prefill-for-common-prompt-lengths). The server only reads local artifacts. It uses the pinned Qwen3-8B checkpoint, the DSpine checkpoint and the vocabulary selected from DSpark. It skips loading the DFlash and DSpark transformer layers. The prompt graphs and decoder share one cache, so use one process per GPU.

```bash
export MINILLM_FORK_WORK="$fork" MINILLM_PCTREE_WORK="$tree" MINILLM_NVFP4_WORK="$work"
MINILLM_BACKEND=nvfp4 "$py" main.py
```

Use the [same request format](../../README.md#responses-api). The combined budget includes chat formatting and the requested output allowance. The default is 1,152 tokens. Set `MINILLM_CONTEXT_LENGTH` to any integer from 1 to 8,320. The API counts a stop token in completion usage. The benchmark reports visible tokens per second and excludes the stop from the numerator. Each request is greedy. The reduced output projection and four-bit weights can change replies from FP16.

Stop the server before benchmarking. To test the real loader in an isolated process, run the following command with the `tiles.json` trial from the prefill check.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.loopback "${paths[@]}" --deployed \
    --policy prompt_tiles4 --trial "$work/tiles.json" --out "$work/http.json"
```

The test checks every prompt ID, generated token, stop and accepted path. It sends HTTP over a private Unix socket and includes request parsing, tokenization, generation and response decoding. The load timer covers the server import and model setup after the benchmark process has initialized CUDA. It excludes process startup and the first client request. Neither the server nor the benchmark requires a listening TCP port for this test.

#### Serve longer prompts

An 8,192-token prompt with a 128-token reply needs a budget of 8,320. Rebuild the NVFP4 libraries if your `rows.so` predates the three-buffer attention kernel.

```bash
MINILLM_BACKEND=nvfp4 MINILLM_CONTEXT_LENGTH=8320 "$py" main.py
```

With the larger budget, the server captures a second decode graph. Both graphs share the model and KV cache. Prompts shorter than 1,152 tokens stay on the original path. The server chooses once per request, using the formatted prompt length.

* **Prefill.** Each layer still fills KV for the entire prompt. In layer 36, only the last query needs an attention result and the following projections. For each large matrix shape, the server checks a faster cuBLASLt plan against the regular FP8 product on the first layer that uses it. It keeps the reference result and reuses the plan on later layers only if the two FP32 outputs matched exactly.
* **Decode.** Four warps in a block read the same prompt keys and values for four pairs of queries. [Three rotating buffers](verify.cuh) let each warp fetch the next keys and values as it processes a tile of 16 positions. The [merge](diagnostics/rows.cu) retains the original softmax reduction order.

To compare both paths on the same 12-key retrieval prompts, stop the server and run the following command. Add `--fixed` or `--dual` to repeat with the optional three-bit weights.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.long_requests "${paths[@]}" \
    --requests 24 --out "$work/long-service.json"
```

The [test](diagnostics/long_requests.py) alternates which path runs first. It times generation from formatted IDs through completion, including the plan checks. It compares tokens, stop IDs, accepted block lengths and lookup flags, checks the KV cache after changing unused entries, and sends a request at each length through the real HTTP handler. These comparisons use the same quantized model. Matching the control says nothing about whether Qwen found the right pickup codes.

#### Optional three-bit MLP

The [fixed table](diagnostics/three.md#what-if-every-group-uses-one-table) and [two-table fit](diagnostics/three.md#can-each-group-choose-its-own-eight-values) change all 36 decode MLPs. The FP8 prompt pass, attention weights and DSpine draft stay fixed. The four-bit server uses `MINILLM_NVFP4_MLP=nvfp4` by default. Choose one of these pairs after setup.

```bash
bash scripts/prepare_5090.sh fixed
MINILLM_BACKEND=nvfp4 MINILLM_NVFP4_MLP=fixed3 "$py" main.py

# Or stop the server, then try the two-table fit.
bash scripts/prepare_5090.sh dual
MINILLM_BACKEND=nvfp4 MINILLM_NVFP4_MLP=dual3 "$py" main.py
```

The loader verifies the fitted file hashes and checks each packed layer against its expanded weights before capturing the graphs. A missing fit stops startup. With the server stopped, replay the `all` plan from the [paired benchmark](diagnostics/three.md#does-the-speedup-preserve-answers).

```bash
"$py" -m benchmarks.nvfp4.diagnostics.loopback "${paths[@]}" --deployed --dual \
    --policy prompt_tiles4 --trial "$work/paired-dual-mix-0.json" --out "$work/dual-http.json"
```

On 320 screening prompts the two-table server matched every benchmark response, stop and pass boundary. The local client measured 1,694 visible tokens/s, including 0.85 ms median overhead per request. The [quality comparison](diagnostics/three.md#does-the-speedup-preserve-answers) uses separate FP16 answers.

### Separate shortlist misses from ranking mistakes

Run the [offline replay](diagnostics/shortlist.py) on a saved 32-slot trial. It verifies the emitted sequence, stop decision, pass boundaries and prompt lookups before comparing scenarios.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.shortlist "${paths[@]}" --policy qkv4 \
    --out "$work/shortlist.json" "$work/qkv.json"
```

First, let the planner consider the recorded next token whenever the 128 suggestions omit it. Keep the draft model's own score and every existing candidate. A missing candidate can still rank too low to enter the tree. Next, raise the score of the recorded parent and child pair by a fixed amount. The [probe](diagnostics/shortlist.cu) uses separate trees and repeats both tests for all three previous-pass states at each prefix. Each scenario follows the positions it would reach. The recorded answer never goes into live decoding.

The projected speed ratio keeps each request's prefill time, answer and mean cost per pass fixed. This estimates how much better suggestions could be worth. Only a live run can tell us what a proposed change costs.

### Fit multiple policies in one process

When two or more policies use compact scales, the benchmark [shares the packed scales and striped weights](matrix.py) for identical source tensors. Each policy keeps its own projection flags. The cache belongs to the experiment and goes away when its engine is released. A single-policy run skips the cache. To check sampling order or memory limits, compare the per-policy output tokens and block lengths against the same prompts run separately. Measure peak allocation with `torch.cuda.max_memory_allocated()` after warming all policies.

### Measure the cost of storing scale factors

The [MLP scale trial](diagnostics/scales.py) uses a separate copy of each eligible projection. It selects 16 E4M3 scale values per matrix using the histogram of the original fitted scales. A dynamic program minimizes error in the integer codes with extra weight on the upper end of the range. A matrix stays unchanged if its mean squared code error exceeds 0.8. The experiment reruns the original weight calibration over those 16 values on the same 60 development prompts.

```bash
levels=("$py" -m benchmarks.nvfp4.diagnostics.scales "${paths[@]}")
"${levels[@]}" --dev "$work/dev.json"
"${levels[@]}" --out "$work/dictionary-mix.json"
"${levels[@]}" --projections down --offset 1 --out "$work/dictionaryd-mix.json"
```

Compare `spine4` and `refit` to see how changing the available scales affects replies and acceptance. Both use one byte per scale. Compare `refit` and `compressed` to isolate the cost of moving that data. The latter reads two four-bit indices per byte and [expands them in registers](diagnostics/levels.cu). The test requires identical tokens, stops and pass boundaries for those two runs. The MLP byte count covers packed weight tensors and their scale arrays, excluding the 16-byte tables passed as kernel arguments. It measures the logical storage of one model, even though all three configurations share GPU memory in this experiment.

### Read fewer MLP weight bits

The [three-bit refit and replay](diagnostics/three.md) replaces selected gate, up and down weights. Compare the compressed kernels with the same values in four-bit storage before measuring speed. Then compare the changed model with both `prompt_tiles4` and the FP16 reference on the same requests.

### Separate long prompt costs from decode

[Cold retrieval](diagnostics/cold.py) fixes the decode path to the [paired KV reads and split draft](diagnostics/README.md#can-we-share-more-reads-without-changing-qwens-attention-values). It varies the precision of the prompt's projection weights and attention scores independently. Every run starts from the same 64 synthetic prompts and an empty logical cache.

```bash
cold=("$py" -m benchmarks.nvfp4.diagnostics.cold "${paths[@]}" --policy mask4 \
      --longest 8192 --extra-queries 64)
for weights in fp8 nvfp4; do
    for attention in sdpa int8; do
        options=()
        if [[ $attention == int8 ]]; then options+=(--int8-qk); fi
        "${cold[@]}" --projections "$weights" "${options[@]}" \
            --out "$work/cold-$weights-$attention.json"
    done
done
CUDA_VISIBLE_DEVICES="" "${cold[@]}" --compare "$work"/cold-{fp8,nvfp4}-{sdpa,int8}.json \
    --out "$work/cold-summary.json"
```

The [INT8 kernel](diagnostics/prompt_int8.py) quantizes each query and key independently. An INT32 dot product and the two scales give a score for the online softmax. Values and the decode cache stay FP16. The NVFP4 path [adjusts the activation ranges](diagnostics/prefill4.py) using the same 60 development prompts as the short-context study. It reuses the calibrated decoder weights in a second layout and releases the FP8 prefill matrices.

Use the [storage controls](diagnostics/storage.py) to isolate three other costs. The `mlp` mode repacks only gate, up and down in NVFP4. The `fp8_half` mode keeps FP8 input and weight precision, writes FP16 in place of FP32 projection results, then restores the per-row scales. Before the product it divides the weight scale by a power of two that bounds the largest possible stored result. Both modes can change greedy decisions.

The flag `--fp16-qk` uses the same attention tiles and causal mask as the INT8 experiment with the original FP16 inputs. With `--last-only`, layer 36 writes all keys and values, then only the final query reads the full prompt. Only that position passes through the output projection and MLP. All draft features come from earlier layers. This final layer uses FP8 weights, FP32 buffers and SDPA even when the preceding layers use smaller temporary buffers or a custom attention kernel.

```bash
for attention in sdpa int8; do
    options=()
    if [[ $attention == int8 ]]; then options+=(--int8-qk); fi
    "${cold[@]}" --projections mlp "${options[@]}" --out "$work/cold-mlp-$attention.json"
done
"${cold[@]}" --fp16-qk --out "$work/cold-fp8-fp16.json"
"${cold[@]}" --last-only --out "$work/cold-fp8-last.json"
half=("${cold[@]}" --projections fp8_half)
"${half[@]}" --out "$work/cold-half-sdpa.json"
"${half[@]}" --fp16-qk --out "$work/cold-half-fp16.json"
"${half[@]}" --fp16-qk --last-only --out "$work/cold-half-fp16-last.json"
"${half[@]}" --int8-qk --last-only --out "$work/cold-half-int8-last.json"
CUDA_VISIBLE_DEVICES="" "${cold[@]}" --compare \
    "$work"/cold-{fp8,nvfp4}-{sdpa,int8}.json "$work"/cold-mlp-{int8,sdpa}.json \
    "$work"/cold-fp8-fp16.json "$work"/cold-half-{fp16,sdpa}.json "$work/cold-fp8-last.json" \
    "$work"/cold-half-{fp16,int8}-last.json --out "$work/cold-extended.json"
```

Compare the wall time to return one token with the time to finish a reply capped at 128. Each prompt asks for twelve codes. Score each position and the full ordered list. The intervals resample whole prompts to keep their answers together. A separate contiguous replay must match every decision for that setting. Use `same_replies` to see how often changing prefill precision preserves the control's complete output and stop.


## Compare against vLLM

The rival uses a separate Python 3.12 environment. The measured installation had vLLM 0.36.0, PyTorch 2.14.0, Triton 3.8.0, Transformers 5.27.1 and FlashInfer 0.7.6.post1. Copy only the requested NVIDIA files, since staging creates symlinks to the source weights. Keep that directory available throughout testing.

```bash
rival="$work/rival"
uv venv --python 3.12 "$work/vllm"
vp="$work/vllm/bin/python"
uv pip install --python "$vp" vllm==0.36.0 torch==2.14.0 transformers==5.27.1 \
    triton==3.8.0 flashinfer-python==0.7.6.post1
.venv/bin/hf download nvidia/Qwen3-8B-NVFP4 \
    --revision ccd10a893cbca613259517c3efe08e151ddf2b8e \
    --include '*.json' --include '*.safetensors' --local-dir "$work/nvidia"
"$py" -m benchmarks.nvfp4.comparison.stage --fork "$fork" --pctree "$tree" \
    --nv "$work/nvidia" --out "$rival"
export VLLM_NO_USAGE_STATS=1 MAX_JOBS=2 FLASHINFER_JIT_PREBUILD_MAX_JOBS=2
v=("$vp" benchmarks/nvfp4/comparison/rival.py --path "$rival" --precision fp8)
for length in 11 13 15; do
  "${v[@]}" --length "$length" --out "$work/competitors" --groups instructions math
done
"${v[@]}" --length 15 --out "$work/confirm" --groups instructions math
"${v[@]}" --length 15 --out "$work/competitors" --groups math64 format reserve_instructions reserve_math short
"${v[@]}" --length 15 --out "$work/competitors" --groups fresh_instructions fresh_math extra_math
```

The [stager](comparison/stage.py) checks both NVIDIA weight shards and adapts only the KV metadata to use BF16 cache entries. It copies the original DSpark tensors under vLLM's expected configuration and confidence-head names. `--precision fp8` selects the **drafter**. The target is NVIDIA's NVFP4 checkpoint in both variants.

To test NVFP4 draft projections, run [quantize_draft.py](comparison/quantize_draft.py) with `--path "$rival" --model models/qwen3-8b` in the separate TensorRT Edge-LLM 0.12.2 environment. Then run `rival.py` with `--precision nv4_body` at lengths 13 and 15. That version keeps the original BF16 embedding and output head because the vLLM DSpark loader used here expects an unquantized output head.

### Scheduling and matrix backend controls

Keep vLLM in one process. The default command above uses interactivity mode. Change one setting at a time and give each distinct configuration its own result name. For example, the following runs disable async scheduling with one sequence, then override the automatically selected linear kernels.

```bash
"${v[@]}" --variant noasync --out "$work/competitors"
for backend in b12x b12x_all flashinfer_b12x torch flashinfer_cudnn; do
  "${v[@]}" --variant noasync --backend "$backend" --out "$work/competitors" \
      --groups pilot_instructions pilot_math
done
```

`b12x` requests the native SM120 implementation for W4A4 projections only. `b12x_all` requests it across precisions. Check the loaded kernels in the runtime log. An unsupported engine combination is a failed attempt and has no speed score. The pilot contains 12 development instructions and 18 development math questions. Only complete runs on the same test groups are eligible to set the comparison speed.

### Profile a vLLM pass

Use the original no-async measurements for the two replay commands. They turn on counters or profiling outside the speed trial. Both recheck returned tokens. The profiler checks the projection counts and kernel ordering. Keep the original attention backend. Recheck the trace layout whenever you change projection formats.

```bash
dsrun=("$work/competitors"/v_ds_15_512_fp8_noasync.{instructions,math}.results.json)
for module in rival_counts rival_trace; do
    "$vp" -m "benchmarks.nvfp4.comparison.$module" --path "$rival" --variant noasync \
        --out "$work/$module.json" "${dsrun[@]}"
done
```

### Compare draft progress on identical text

Use the same FP16 reference file for [MiniLLM's forced pass walk](forced.py) and [vLLM's replay](comparison/rival_forced.py). Both consume the original prompts, one at a time. Count the returned decisions after prefill, including a stop if one was sampled. Divide by the actual number of draft passes for each engine.

```bash
"$vp" -m benchmarks.nvfp4.comparison.rival_forced --path "$rival" --variant noasync \
    --timed "$work/competitors" --reference "$work/fp16-full.json" --out "$work/v-forced.json"
```

[vLLM's trace sampler](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/sample/trace_replay.py) compares each draft with the saved IDs and commits the matching prefix plus one decision. It stops at the trace length. For each task, the control first checks the tokens and number of passes on three of vLLM's own replies with and without the override. The FP16 replay then checks every returned ID and cross-checks request counts against global metrics. Keep both forced runs out of the speed ranking. The override changes sampling and adds work.

### Change the output head

The default checkpoint leaves the output projection in BF16. [Export](comparison/quantize_head.py) two extra targets with identical NVIDIA body tensors. The FP8 version uses tensor scaling. The NVFP4 version uses the same 60 development prompts as our verifier. The exporter checks that the source output weights equal Qwen's original matrix. It also creates an optional draft with its duplicate output tensor omitted, but only if the two originals match exactly. This asks the runtime to share the target's projection. These are additional checkpoints run by stock vLLM. Keep the unmodified checkpoint as a separate control.

```bash
"$py" -m benchmarks.nvfp4.comparison.quantize_head "${paths[@]}" \
    --path "$rival" --dev "$work/dev.json" --share-draft
for head in fp8 nv4; do
    "${v[@]}" --variant noasync --lm-head "$head" --out "$work/competitors"
    "${v[@]}" --variant noasync --lm-head "$head" --shared-head --out "$work/competitors"
done
```

For a fixed BF16 target head, try vLLM's native [draft-only quantization option](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/speculative.py). This requires the draft export without its own copy of the head. Verify support in the installed runtime and exclude failed starts.

```bash
for precision in fp8 nvfp4; do
    "${v[@]}" --variant noasync --shared-head --draft-head "$precision" --out "$work/competitors"
done
```

### Compare a sequential draft with DSpark

Keep the NVFP4 target and output head, the scheduler and the 30 pilot prompts fixed. The [Red Hat EAGLE3 draft](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/1bd6def50bb39f63760358017b4ce070929a5fb7) ships its own weights and output vocabulary. vLLM reads the checkpoint natively. The runner verifies both files before loading the model.

```bash
.venv/bin/hf download RedHatAI/Qwen3-8B-speculator.eagle3 config.json model.safetensors \
    --revision 1bd6def50bb39f63760358017b4ce070929a5fb7 --local-dir "$rival/eagle3"
for depth in 1 3 5 7; do
    e=(--path "$rival" --eagle3 --length "$depth" --variant noasync --lm-head nv4)
    "$vp" -m benchmarks.nvfp4.comparison.rival "${e[@]}" --out "$work/competitors" \
        --groups pilot_instructions pilot_math
    key="v_eagle3_${depth}_noasync_head_nv4"
    "$vp" -m benchmarks.nvfp4.comparison.rival_counts "${e[@]}" \
        --out "$work/counts-$key.json" "$work/competitors/$key".{pilot_instructions,pilot_math}.results.json
done
```

For the DSpark comparison use `--length 15 --variant noasync --lm-head nv4 --shared-head` in both commands. The corresponding key is `v_ds_15_512_fp8_noasync_head_nv4_shared`. Count decisions returned after prefill per draft call and divide the original wall time by the same call count. The counter replay checks that the tokens and stop decision match the timed run.

### Change the target head while keeping DSpine's vocabulary weights in BF16

The [vLLM transition scorer](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/qwen3_dspine.py) reads rows of the draft's vocabulary matrix to score successors. The [staging script](comparison/spine_head.py) gives that draft a separate copy of NVIDIA's BF16 output weights. This lets vLLM use a quantized head on the target. It requires the NVIDIA target and the head exports above. Reuse the DSpine directory for SGLang below.

```bash
.venv/bin/hf download tencent/Qwen3-8B-DSpine-b16 config.json model.safetensors \
    --revision bdf1fb7373e72ef19139f66b4b259b9cac49bee6 --local-dir "$rival/dspine"
"$py" -m benchmarks.nvfp4.comparison.spine_head --path "$rival"
for length in 15 23 31; do
    "${v[@]}" --dspine --length "$length" --variant noasync --lm-head nv4 \
        --groups pilot_instructions pilot_math --out "$work/competitors"
done
"${v[@]}" --dspine --length 31 --variant noasync --lm-head fp8 \
    --groups pilot_instructions pilot_math --out "$work/competitors"
```

The draft considers 16 successors at each step. The two longer configurations extrapolate beyond its trained block size. vLLM loads the native DSpine architecture through its DFlash interface. Check for `DSpineDraftModel` in the startup log.

All three NVFP4 lengths returned identical replies and stops on the pilot. Their speeds were within 0.3% of each other. Repeat the loop with `--groups instructions math` to give each setting the full 320 requests.

### Give vLLM a DFlash2 draft

The [SGLang Arbora comparison](comparison/arbora.md) uses the same base draft below for the single-drafter path scorer and DDTree. It also measures the separate expert checkpoint.

Both the [H20 draft](https://huggingface.co/zeng164/Qwen3-8B-speculator.dflash2-block16-H20) and the [Arbora draft](https://huggingface.co/arbora-anon/arbora-qwen3-8b-dflash2-drafter) use the [vLLM DFlash2 model](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/qwen3_dflash2.py). The checkpoint selects that implementation through the `dflash` method. The runner checks the configuration and weight files. Keep the target, stop rules, concurrency and prefix settings from the other vLLM trials.

```bash
.venv/bin/hf download zeng164/Qwen3-8B-speculator.dflash2-block16-H20 config.json model.safetensors \
    --revision fcf2d20449fa5086698f5329d756055770db7fed --local-dir "$rival/dflash2_zeng"
.venv/bin/hf download arbora-anon/arbora-qwen3-8b-dflash2-drafter config.json model.safetensors \
    --revision ef1fa978d60db1c04434164a954e446d81245fd6 --local-dir "$rival/dflash2_arbora"
for head in fp8 nv4; do
    for depth in 7 11 13 15; do
        "${v[@]}" --dflash2 zeng --length "$depth" --lm-head "$head" --variant noasync \
            --groups pilot_instructions pilot_math --out "$work/competitors"
    done
    "${v[@]}" --dflash2 zeng --draft-bf16 --lm-head "$head" --variant noasync \
        --groups pilot_instructions pilot_math --out "$work/competitors"
    "${v[@]}" --dflash2 arbora --lm-head "$head" --variant noasync \
        --groups pilot_instructions pilot_math --out "$work/competitors"
done
```

Omit `--groups` for the 320-request run. Give `rival_counts` the same draft and head arguments. For the 15-token FP8 draft with the FP8 head the result key is `v_dflash2_zeng_15_fp8_noasync_head_fp8`. Early 15-token pilot files use `v_dm-fp8-native` for the H20 checkpoint and `v_ar-fp8-native` for Arbora. The draft revision in each file identifies the weights.

### Choose attention and scheduling independently

The vLLM runs use one request at a time with prefix caching disabled. To compare attention backends, run the same draft configuration with these variants and keep the output directories for each launch separate.

| `--variant` | Target attention | Scheduling |
| --- | --- | --- |
| `interactivity` | vLLM default | vLLM default |
| `noasync` | vLLM default | Synchronous |
| `infer` | FlashInfer | vLLM default |
| `infer_sync` | FlashInfer | Synchronous |

Each of these keeps `performance_mode=interactivity`. The separate `--backend` option selects the linear algebra kernels. Check the vLLM startup log to see what the defaults resolve to on the installed build. Include the same options in counter replays.

### Refine parallel predictions with XPress

[Qwen3-8B-XPress-b16](https://huggingface.co/UIUC-SSAIL/Qwen3-8B-XPress-b16/tree/278146509737924005a8e15d64787a32b27bb7ad) predicts 15 positions beside the current token. A Jacobi pass updates all 15 guesses in parallel using the previous guesses as context. Extra passes cost time even when the guesses have already settled. Measure both the iteration count and the shortlist per position.

On this 5090, the default fused launch in [vLLM 0.36](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/spec_decode/xpress/kernels.py) requested more shared memory than one block could use. The [runner](comparison/xpress.py) sets smaller tiles in the benchmark process. `split` calls the existing separate MLP path with stacked gate and up weights. `small` keeps the MLP fused. For an FP8 head, restore the batch and slot axes of the logits with a view. These are tuned vLLM runs. Each configuration gets a new interpreter. A separate configuration directory links the pinned weights when the pass count changes.

```bash
.venv/bin/hf download UIUC-SSAIL/Qwen3-8B-XPress-b16 config.json model.safetensors \
    --revision 278146509737924005a8e15d64787a32b27bb7ad --local-dir "$rival/xpress"
for head in nv4 fp8; do
    for passes in 2 3 4 6; do
        "${v[@]}" --xpress --xpress-passes "$passes" --xpress-topc 256 \
            --variant noasync --lm-head "$head" --out "$work/competitors" \
            --groups pilot_instructions pilot_math
    done
done
xp=(--xpress --xpress-passes 6 --xpress-topc 256 --xpress-kernel split --variant noasync --lm-head nv4)
"${v[@]}" "${xp[@]}" --out "$work/competitors" --groups instructions math
```

Use `--xpress-topc` for shortlists from 32 to 1,024 candidates in powers of two. Use `--draft-bf16` to keep the draft backbone in BF16. Pass the same settings to `rival_counts` when replaying acceptance. The last command writes results under `v_xpress_6p_256c_split_fp8_noasync_head_nv4`.

For example, compare four refinement rounds and 128 candidates with the six-round configuration above. Time the requests first, then replay them for pass counts and kernel durations.

```bash
xp=(--xpress --xpress-passes 4 --xpress-topc 128 --xpress-kernel split --variant noasync --lm-head nv4)
"${v[@]}" "${xp[@]}" --out "$work/competitors" --groups instructions math
xprun=("$work/competitors"/v_xpress_4p_128c_split_fp8_noasync_head_nv4.{instructions,math}.results.json)
for module in rival_counts rival_trace; do
    "$vp" -m "benchmarks.nvfp4.comparison.$module" --path "$rival" "${xp[@]}" \
        --out "$work/xpress-$module.json" "${xprun[@]}"
done
```

The split XPress path runs three more projections after the draft vocabulary scores and two MLP products per refinement round. The [profiler](comparison/rival_trace.py) checks the order of these kernels before assigning times. `xpress_refinement` covers the first latent update through the last candidate selection. The three setup projections count toward `draft_search_and_update`. Compare the total GPU duration separately from the wall time in the speed trial.

### Change the reply length

Measure the same prompts with output limits of 1, 8, 32 and 128. The [report](comparison/limits.py) includes early stops and a separate comparison of requests where both engines reached the limit. The one-token run includes prefill and the cost of completing the request.

```bash
limits=benchmarks.nvfp4.comparison.limits
"$py" -m "$limits" run "${paths[@]}" --policy prompt_tiles4 --out "$work/cap-own.json"
"$vp" -m "$limits" rival --path "$rival" "${xp[@]}" --out "$work/cap-v.json"
"$py" -m "$limits" report --fork "$fork" --rival-run "${xprun[0]}" \
    --out "$work/caps.json" "$work/cap-own.json" "$work/cap-v.json"
```

Use the same rival arguments and matching full-length run for a different draft. The report checks the target, draft and tokenizer revisions and rejects changes to the runtime settings.

### Reduce the draft vocabulary

[Export smaller DSpark checkpoints](comparison/prune.py) for [vLLM’s Qwen3 implementation](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/qwen3_dspark.py). A smaller projection reads fewer weights, but the draft can miss a useful successor. Rank rows by the norm of the Markov input vector and always include both stop IDs. This is the [same selection rule](../pctree/parallel.py) as MiniLLM. It uses no prompts.

Keep the full input embedding and Markov input table so the draft can read any token the target emits. Slice the LM head and Markov **output** table in the same order. vLLM maps draft IDs back to target IDs by adding the saved offsets. The verifier still scores the full vocabulary.

```bash
"$py" -m benchmarks.nvfp4.comparison.prune --path "$rival"
for rows in 8192 16384 32768 49152 65536 98304; do
    "${v[@]}" --variant noasync --lm-head nv4 --draft-vocab "$rows" \
        --groups pilot_instructions pilot_math --out "$work/competitors"
done
```

The exporter shares the unchanged backbone across these six directories via symlinks. Keep them together. Compare the leading pilots on `--groups instructions math` with a full-vocabulary control that omits `--draft-vocab`. Record the separate checkpoint digests, acceptance and time per pass. A 30-prompt pilot alone cannot establish a speedup.

For a second ranking, standardize the row norms of both Markov tables and the negative log of one plus the token ID. Weight these features by 1, 2 and 0.5 respectively. This favors tokens with a strong effect as successors and tokens with smaller IDs. We chose the coefficients using development coverage. Check the resulting speed directly, since high coverage alone does not imply longer accepted paths.

```bash
"$py" -m benchmarks.nvfp4.comparison.prune --path "$rival" \
    --joint-ranking --sizes 16384 32768 49152 65536
for rows in 16384 32768 49152 65536; do
    "${v[@]}" --variant noasync --lm-head nv4 --draft-vocab "$rows" --joint-ranking \
        --groups pilot_instructions pilot_math --out "$work/competitors"
done
```

To isolate ranking from differences between independently initialized engines, keep one runtime open and swap the reduced readout in place. This [diagnostic](comparison/head_swap.py) checks every original tensor, the stored table hashes and the addresses of all live output tensors. It changes the two successor tables and the draft ID map, warms each setting and runs the same 30 prompts four times. Run both starting orders. Compare the complete IDs and the stop on every request. Use regular launches for the competitive ranking.

```bash
for first in input joint; do
    flags=()
    if [[ "$first" == joint ]]; then flags+=(--joint-ranking); fi
    "$vp" -m benchmarks.nvfp4.comparison.head_swap --path "$rival" --draft-vocab 32768 \
        "${flags[@]}" --out "$work/swap-$first.json"
done
```

When changing datasets, keep the original model paths and pass `--inputs-file path/to/inputs.json` to `comparison.rival`. By default it reads `data.json` under `--path`. Independent launches can change floating-point results. A different output stream can change both the number of passes and the visible token count.

### Swap decoder weights between runtimes

[Export](comparison/matched.py) MiniLLM's 252 calibrated projections into the NVIDIA checkpoint layout. [Load](comparison/crossover.py) the original NVIDIA projections in MiniLLM as the reverse check. The converters preserve E2M1 codes and E4M3 group factors, including signed zeros. The exported global weight scales use the FP32 format of the checkpoint. QKV and gate/up matrices can share a scale in both directions.

```bash
for head in bf16 fp8 nv4; do
    "$py" -m benchmarks.nvfp4.comparison.matched --work "$work" --path "$rival" --lm-head "$head"
    "${v[@]}" --variant noasync --matched --lm-head "$head" --out "$work/competitors"
done
for policy in quick4 spine4; do
    "$py" -m benchmarks.nvfp4.comparison.crossover "${paths[@]}" --path "$rival" \
        --policy "$policy" --out "$work/swap-$policy.json"
done
```

Each engine keeps its own prefill path, activation scaling, cache type, vocabulary head and drafting strategy. MiniLLM uses these matrices only for decode. vLLM uses them throughout. Check the two weight choices within each engine before drawing cross-engine conclusions. This controls the compressed decoder weights, while other numerical differences can change replies and pass counts.

### Compile a PyTorch control

[torchchain.py](comparison/torchchain.py) uses the PyTorch, FlashInfer and Triton versions in the vLLM environment. This is a separate batch-one implementation. It compiles prompt and decode layers and the Markov transition with Inductor, uses FlashInfer packing and PyTorch scaled matrix multiplication, and captures decode in a CUDA graph. A chain uses 15 predictions and one known token. The target has NVIDIA NVFP4 body weights and a BF16 or FP8 head. The draft runs in FP8. Four development outputs are checked by contiguous, proposal-free replay. Prompt lengths are warmed before timing. The runner discards the trial if compilation occurs during measurement.

```bash
pt=("$vp" -m benchmarks.nvfp4.comparison.torchchain --path "$rival" \
    --out "$work/competitors" --prompt)
"${pt[@]}" --head bf16 --topk 256
for k in 64 256 512; do "${pt[@]}" --head fp8 --topk "$k"; done
for k in 256 512; do
    "${pt[@]}" --head fp8 --topk "$k" --groups instructions math
done
```

## Other runtimes

Each runtime runs on the same otherwise idle card in a separate Python 3.12 environment. Use the staged IDs and checkpoints from the vLLM section. All the [Python runners](comparison/rival.py) warm up before the measured requests, ask for greedy token IDs, disable prefix reuse and include the first token and the terminal decision in wall time. They leave out the terminal ID when counting visible tokens. Use a new output directory for each repeat.

| Runtime | Torch | Transformers | FlashInfer |
| --- | --- | --- | --- |
| SGLang 1.0.1 | 2.15.0 | 5.19.0 | 0.7.7 |
| TensorRT-LLM 1.3.0 | 2.14.0 | 5.5.4 | 0.6.18 |

The [SGLang and TensorRT-LLM controls](comparison/servers.py) use the same target weights, BF16 KV and draft checkpoint. SGLang uses FP8 draft projections. TensorRT-LLM uses its DSpark implementation with the vanilla draft attention backend. Check the exact module versions above before running the commands.

```bash
server=(-m benchmarks.nvfp4.comparison.servers)
for length in 7 11 15; do
    "$work/sg/bin/python" "${server[@]}" sglang --path "$rival" --length "$length" \
        --out "$work/competitors" --groups instructions math
done
"$work/trt/bin/python" "${server[@]}" tensorrt_llm --path "$rival" --length 15 \
    --out "$work/competitors" --groups instructions math
```

To check whether cheaper output projections help DSpark on either runtime, use the same [head exports](#change-the-output-head) as vLLM. The SGLang head pilots used the 1.0.0 environment described below. For FP8 the SGLang runner writes a sibling configuration directory with aliases for its fused QKV and gate/up modules. It checks each source projection and links the exact same tensors. Keep the original BF16 runs and check the logs for unsupported projection formats. Only compare a variant after the pilot and both main groups finish.

```bash
for head in fp8 nv4; do
    for runtime in sglang tensorrt_llm; do
        runner="$work/trt/bin/python"
        if [[ "$runtime" == sglang ]]; then runner="$work/sg-spine/bin/python"; fi
        cmd=("$runner" "${server[@]}" "$runtime" --path "$rival" \
             --lm-head "$head" --out "$work/competitors")
        if [[ "$runtime" == tensorrt_llm && "$head" == fp8 ]]; then
            cmd+=(--trt-fp8-cublas)
        fi
        "${cmd[@]}" --groups pilot_instructions pilot_math &&
            "${cmd[@]}" --groups instructions math
    done
done
```

On this 5090 the default FP8 LM head in TensorRT-LLM 1.3.0 failed to launch `cudaCoreGemmV2` at small row counts. The explicit `--trt-fp8-cublas` workaround selects the runtime’s own `cublas_scaled_mm` path for that head. It uses a registration hook only during model construction. The embedding and the decoder stay unchanged. The output file name ends in `_fp8_cublas` and the manifest records the number of affected heads. We observed one. Keep this variant separate from the default TensorRT-LLM configuration.

For TensorRT-LLM, keep the target and KV precision fixed and change the drafter. Use the original DFlash checkpoint from the fork setup and the [two DFlash2 exports](#give-vllm-a-dflash2-draft). The runner verifies the draft weights and config before loading the model. Each 16-position block includes one known token and up to 15 guesses.

The runner creates adjacent `_trt` directories with links to the original BF16 weights. Both copies preserve the convolution and candidate selector settings.

- **Arbora** uses grouped-query attention. Its config also includes a 64-dimensional rotary setting for an unused attention architecture. TensorRT-LLM 1.3.0 gives that field priority over the actual 128-dimensional head. The copy omits `qk_rope_head_dim` and declares BF16 because the source leaves its dtype unspecified.
- **H20** exposes a nested Qwen3 config. The copy moves it to the top level and maps hidden states 2, 10, 18, 26 and 34 to the outputs of layers 1, 9, 17, 25 and 33. It carries over noncausal attention inside the draft block.

When the executor returns them, each row records accepted and proposed token counts and the number of verification steps that had a draft. Divide the total accepted count by the total step count to measure accepted guesses per pass. Keep the verifier's own next prediction separate.

```bash
ln -s "$(realpath "$fork/dflash")" "$rival/flat_dflash"
for draft in zlab arbora zeng; do
    "$work/trt/bin/python" "${server[@]}" tensorrt_llm --path "$rival" \
        --dflash "$draft" --length 15 --out "$work/competitors" \
        --groups pilot_instructions pilot_math
done
```

For shorter proposals, use `--length 7` or `--length 11`. For the target projection, use `--lm-head nv4` or `--lm-head fp8 --trt-fp8-cublas`. Keep the draft weights in BF16. Omit `--groups` to measure the initial 320 requests.

SGLang also supports Domino via its DFlash loader. The startup log should explicitly report the Domino rollout. This alternative uses the original BF16 draft weights.

```bash
hf download Huang2020/Qwen3-8B-Domino-b16 --revision 9a2c3213cbe7b0718805aa92ab1e1404ee028a90 \
    --include config.json --include model.safetensors --local-dir "$rival/flat_domino"
echo "433c6cf7662d96d1dc16fe822925ca34abe37c50499615eedc7917975e87e11d  $rival/flat_domino/model.safetensors" | sha256sum -c
"$work/sg/bin/python" "${server[@]}" sglang --path "$rival" --domino --out "$work/competitors"
```

For DSpine, use a separate Python 3.12 environment with development headers. This run used [Tencent's SGLang plugin](https://github.com/Tencent/DSpine/tree/da98bf5396d4305a3b2c456ae23630db2edabd47), SGLang 1.0.0, sglang-kernel 0.4.11, PyTorch 2.14.1, Transformers 5.19.0 and FlashInfer 0.7.4. The plugin requires the BF16 Qwen3 draft. The target remains the NVIDIA NVFP4 checkpoint. The first JIT compilation and autotuning can take several minutes and happen before measurement.

```bash
sgsp="$work/sg-spine/bin/python"
uv pip install --python "$sgsp" torch==2.14.1 sglang==1.0.0 sglang-kernel==0.4.11 \
    transformers==5.19.0 flashinfer-python==0.7.4 \
    'git+https://github.com/Tencent/DSpine.git@da98bf5396d4305a3b2c456ae23630db2edabd47'
hf download tencent/Qwen3-8B-DSpine-b16 --revision bdf1fb7373e72ef19139f66b4b259b9cac49bee6 \
    --include config.json --include model.safetensors --local-dir "$rival/dspine"
echo "76414e36946fc8bf4b7875c1b0152b3a360830c9c4286872348cdd912623fd0f  $rival/dspine/model.safetensors" | sha256sum -c
for length in 7 11 15; do
    "$sgsp" "${server[@]}" sglang --path "$rival" --spine bf16 --length "$length" \
        --out "$work/competitors" --groups instructions math
done
```

For a separate SGLang control we also tested the [public DSpine tree](https://huggingface.co/Bobliu/Qwen3-8B-DSpine-tree48/tree/ca30268c7daf22061c4e224c6aeb1aca3fd2b6c7). The [launcher](comparison/spine_tree.py) uses the same Tencent tensors and dense output head as the chain above. It checks the tree source and the five patched files before importing SGLang. Only the number of verification slots changes across these runs. Each tree proposes up to 31 tokens along a path.

Use a **separate disposable environment** for the tree. The upstream scripts modify SGLang, the DSpine plugin and a FlashInfer header in that installation. Review the pinned sources first. Use a fresh, private JIT cache and omit the part of the upstream script that deletes cached modules. Do not reuse this environment for the chain comparison.

```bash
uv venv --python 3.12 "$work/sg-tree"
treepy="$work/sg-tree/bin/python"
uv pip install --python "$treepy" torch==2.14.1 sglang==0.5.22 sglang-kernel==0.4.9 \
    transformers==5.19.0 flashinfer-python==0.7.1 \
    'git+https://github.com/Tencent/DSpine.git@75cade7ab0307fc2daac8eda95337705226b217e'
hf download Bobliu/Qwen3-8B-DSpine-tree48 --revision ca30268c7daf22061c4e224c6aeb1aca3fd2b6c7 \
    --local-dir "$rival/spine_tree" --include config.json --include 'tree/*'
(
    export HOME="$(mktemp -d "$(realpath "$work")/sg-tree-cache.XXXXXXXX")"
    export XDG_CACHE_HOME="$HOME/.cache" FLASHINFER_WORKSPACE_BASE="$HOME" \
        TORCH_EXTENSIONS_DIR="$HOME/torch_ext" TRITON_CACHE_DIR="$HOME/triton" \
        HF_HOME="$HOME/hf" TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD" \
        SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 MAX_JOBS=2
    patchdir="$rival/spine_tree/tree/p4tree"
    sed '/^roots =/,$d' "$patchdir/apply_fi_mask_patch.py" > "$HOME/patch_header.py"
    CUDA_VISIBLE_DEVICES="" "$treepy" "$patchdir/apply_tree_patch_fast.py"
    CUDA_VISIBLE_DEVICES="" "$treepy" "$HOME/patch_header.py"
    for nodes in 48 32 64; do
        "$treepy" "${server[@]}" sglang --path "$rival" --spine bf16 --tree-nodes "$nodes" \
            --out "$work/competitors" --groups pilot_instructions pilot_math
    done
)
```

Run the two fastest widths on `--groups instructions math` with the same private cache. Exclude the initial FlashInfer compilation and autotuning from the request timer.

The [TensorRT Edge-LLM control](comparison/edge.py) uses version 0.12.2 with TensorRT 11.5.0.63 on CUDA 13. Build against the original NVIDIA target metadata and the complete NVFP4 DSpark export from [quantize_draft.py](comparison/quantize_draft.py). The conversion environment had ModelOpt 0.45.0 and Transformers 5.17.0. The engine builder requires a chat template even though the benchmark supplies preformatted IDs.

```bash
"$py" -c 'import json, pathlib, sys
pathlib.Path(sys.argv[1], "chat_template.jinja").write_text(
    json.loads(pathlib.Path("models/qwen3-8b/tokenizer_config.json").read_bytes())["chat_template"]
)' "$work/nvidia"
tensorrt-edgellm-build --model-dir "$work/nvidia" --engine-dir "$work/quick32" \
    --spec-type dspark --draft-model-dir "$rival/draft_nvfp4" --max-input-len 1024 \
    --max-kv-cache-capacity 1280 --max-batch-size 1 --max-spec-verify-tokens 32
python -m benchmarks.nvfp4.comparison.edge --engine "$work/quick32" \
    --checkpoint "$work/nvidia" --draft "$rival/draft_nvfp4" --width 32 --topk 6 \
    --path "$rival" --out "$work/competitors"
```

For DFlash, Domino and JetSpec use the tree widths, draft limits and top-k values in [NVIDIA’s Edge-LLM comparison](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/docs/source/user_guide/tech_blogs/speculative-decoding-method-comparison.md). NVIDIA measured those settings on Jetson Thor. Run them on the 5090 with the same prompt IDs as MiniLLM. In the Edge-LLM conversion environment, reuse `$rival/data.json`, `flat_dflash` and `flat_domino` from above.

```bash
hf download JetSpec/jetspec-qwen3-8b config.json model.safetensors \
    --revision 020a198caefde24a2891ad827cba7fb977ccdc36 --local-dir "$rival/flat_jetspec"
for kind in dflash domino jetspec; do
    python -m benchmarks.nvfp4.comparison.quantize_draft --path "$rival" \
        --model models/qwen3-8b --kind "$kind"
done
```

Build each engine separately. The driver checks that its target and draft use the same method. A proposal length of zero in the recorded settings means Edge-LLM chose the native length.

```bash
for kind in dflash domino jetspec; do
    case $kind in
        dflash) width=64 draft_limit=16 topk=8 ;;
        domino) width=60 draft_limit=60 topk=4 ;;
        jetspec) width=64 draft_limit=128 topk=8 ;;
    esac
    engine="$work/${kind}_$width"
    draft="$rival/draft_$kind"
    tensorrt-edgellm-build --model-dir "$work/nvidia" --engine-dir "$engine" \
        --spec-type "$kind" --draft-model-dir "$draft" --max-input-len 1024 \
        --max-kv-cache-capacity 1280 --max-batch-size 1 \
        --max-spec-verify-tokens "$width" --max-spec-draft-tokens "$draft_limit"
    python -m benchmarks.nvfp4.comparison.edge --engine "$engine" \
        --checkpoint "$work/nvidia" --draft "$draft" --width "$width" --topk "$topk" \
        --path "$rival" --out "$work/competitors"
done
```

The [llama.cpp control](comparison/llama.md) uses a pinned C++ build and passes the same prompt IDs through its server context.

The [tqLLM control](comparison/tqllm.md) pairs a quantized GGUF target with DSpine. It uses the library's native ID interface and verifies a single chain.

The [flyx control](comparison/flyx.md) uses its native CUDA session and reads the terminal token directly. Compare the automatic round controller with fixed chains and draft trees. The adapter rejects prefix reuse and records the active draft precision.

### ExLlamaV3

The [EXL3 runner](comparison/exl.py) uses [ExLlamaV3 1.7.6](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.6) with PyTorch 2.13.0 and the existing DFlash checkpoint. Use a separate environment with the matching release wheel. The 3.0 and 4.0 bits-per-weight exports both use a six-bit output head. The runner checks their exact weights, configuration and tokenizer. It passes token IDs directly to a greedy job, resets the page table before every request and rejects cached tokens. Physical cache capacity rounds up to whole pages with room for the final speculative pass. The logical request limit stays at 1,152.

```bash
for bits in 3 4; do
    revision=c663f6db9256da28873d311634f481caeb81a2ef
    if [[ "$bits" == 4 ]]; then revision=1fd66d10f8fbdf071a0ff35842a2d1bf0df94b45; fi
    hf download turboderp/Qwen3-8B-exl3 --revision "$revision" \
        --include '*.safetensors' --include '*.json' --include 'merges.txt' \
        --local-dir "$work/exl-$bits"
    exl=(python -m benchmarks.nvfp4.comparison.exl --path "$rival" --bits "$bits"
        --model "$work/exl-$bits" --draft "$fork/dflash" --out "$work/competitors")
    for length in 5 7 11 15; do
        "${exl[@]}" --length "$length" --groups pilot_instructions pilot_math
    done
    "${exl[@]}" --length 15 --dynamic --groups pilot_instructions pilot_math
    "${exl[@]}" --length 7 --sparse 32768 --groups pilot_instructions pilot_math
    "${exl[@]}" --length 11 --dynamic --sparse 32768 --groups pilot_instructions pilot_math
done
```

The dynamic option lets the runtime shorten the verification window. The sparse option limits the draft head to a vocabulary subset. Its frequency profile starts empty in each process. Verification still uses the full target head. Repeat selected configurations with `--groups instructions math` and a new output directory for each additional launch.

## Grade separately

Use the [pinned Google IFEval checker](https://github.com/google-research/google-research/tree/b58316bfe718ba898b4a6f332624186b17140061/instruction_following_eval) in an isolated Python environment. The checker sees decoded replies after timing ends. It receives no model or GPU.

```bash
uv venv --python 3.12 "$work/grade"
grade="$work/grade/bin/python"
uv pip install --python "$grade" absl-py==2.5.1 langdetect==1.0.9 \
    immutabledict==4.3.1 nltk==3.10.4
export NLTK_DATA="$PWD/$work/nltk"
"$grade" -m nltk.downloader -d "$NLTK_DATA" punkt_tab
checker=instruction_following_eval
revision=b58316bfe718ba898b4a6f332624186b17140061
mkdir -p "$work/$checker"
for file in evaluation_lib instructions instructions_registry instructions_util; do
  curl --fail --location --silent --show-error \
      "https://raw.githubusercontent.com/google-research/google-research/$revision/$checker/$file.py" \
      --output "$work/$checker/$file.py"
done
export PYTHONPATH="$PWD/$work:$PYTHONPATH"
```

The [paired report](comparison/report.py) accepts a policy name followed by one or more raw trials, or a directory of rival results. It checks prompts, limits, terminal IDs and prefix reuse. Repeated trials must have identical replies before their per-request times can be averaged. Resampling draws whole requests from each workload separately, with the same indices on both sides.

Use `--race` with a candidate followed by the complete list of primary comparison engines to repeat the selection in every resample. This accounts for uncertainty over which configuration won the initial trials. On a separate held-out workload keep the chosen configuration fixed. The ratio of correct replies per second charges the wall time of all requests including failures. It counts a reply once if it passes the task checker, regardless of length.

The `twice_fastest` entry solves for 2× the leading throughput while keeping the candidate's actual replies, stops and first-token time. One estimate changes only the average time per pass. The other changes only the average number of decisions per pass. Positive `slack_us_per_pass` is how much time we can still spend. Negative values give the saving we need. In each resample the deadline moves with the fastest competitor on those same prompts. If first-token time alone consumes the entire budget, improving decode cannot reach it.

The `request_costs` table groups the same prompts for all engines by the visible length of the FP16 reference answer. Each group uses its own fastest configuration. Check how often MiniLLM cut wall time, how often it delivered twice the token rate, and what fraction of the time went into the first token. A fast token rate can still mean a longer wait if the reply grew. Calls with empty competitor replies count toward elapsed time and have no per-request rate ratio.

### Compare the fastest settings on new prompts

First choose one configuration per runtime using the combined 128 + 192 timing set. Use total visible tokens divided by total wall time. Save the prompt digests, model and runtime versions, build fingerprints, generation settings and planned repeats before generating any of the fresh answers.

The initial screening includes independently repeated configurations. Greedy decoding gave different replies in some of the ExLlamaV3 repeats. After observing this on the screening set we chose the following rule for all external contenders. Supply the first run before the repeat. Average times for identical outputs and recorded paths. If either task changes, use the entire first launch for both tasks and score the second separately. The plan records this as `initial_disagreement: first_complete_launch`. With `--panel`, the report verifies the chosen contenders’ screening file hashes and records changes, second-run speed and grades under `screening_repeats`. These checks are separate from the fresh trial.

Run each chosen configuration twice in separate processes on `fresh_instructions fresh_math extra_math`. Supply both result directories or both raw MiniLLM files with each `--data` argument. Include the unquantized reference once for grading. Use `--panel` with the frozen JSON plan and `--against` with the named vLLM control. The report checks the candidate fingerprints, runtime versions, configurations, prompts and number of launches. It requires matching replies and stops for averaging. The default is to stop if a runtime changes its answer. Set `on_disagreement` to `first_complete_launch` in the frozen protocol before testing to report two differing launches separately. A difference on any of the three groups selects the entire first launch for that engine. This includes changes to a stop ID or to a recorded acceptance path. The `repeatability` entry counts changed replies and differences in paths with identical replies separately. It also recomputes the speed and quality comparisons using the second run of every affected engine while keeping the other estimates fixed.

The panel compares against each frozen configuration. It also takes the fastest of them on the 225 instructions, the 338 math questions and the full set of 563 requests. Repeating that choice in each bootstrap sample allows a different engine to win each time. The additional 581 math answers enter the quality check only.

The `launch_rates` check shows variability across the two measured launches. Give the report the initial and repeat paths in the same order for every engine. It pairs the initial runs together, then the repeats. A final stress check compares MiniLLM’s slower launch with the fastest observed control launch. Prompt resampling measures a separate source of uncertainty.

A separate ranking uses correct replies per second, including the time spent on every failed answer. The report also compares speed where the two engines returned exactly the same IDs and stop. Treat this subset as a diagnostic. It favors shorter and more predictable replies.

Pass `--samples "$work/samples.json"` alongside `--panel` to save aligned request lengths, measured times and grades. Each prompt assigns a local number to every distinct reply and stop, starting with zero for the FP16 reference. This preserves exact matches between any two engines without publishing prompt or reply text. The additional math set has no timing column.

The exact comparisons also show where replies diverge. At 1, 8, 32 and 128 decisions, `decision_prefixes` counts how many FP16 replies reach that length and how many candidates match **every** decision through that point. A stop counts as a decision. If the candidate stops earlier, it still counts in the denominator. A later matching token cannot undo a mismatch. These are greedy continuations. The [precision replay](diagnostics/precision.py) asks a separate question by feeding both models the same FP16 history at every position.

Use Python's standard library to recompute the rates or estimate a different mix. For example, the second command gives instructions 80% of requests. It weights mean tokens and mean wall time separately and then selects the leading runtime for that mix. This is an estimate from the same two sets of requests.

```bash
python3 benchmarks/nvfp4/comparison/samples.py "$work/samples.json"
python3 benchmarks/nvfp4/comparison/samples.py "$work/samples.json" --instructions 0.8
```

The [audit](comparison/audit.py) needs only Python and NumPy. It repeats the 10,000 paired draws, selects the fastest runtime again in every draw and recomputes the interval for the time available per pass at 2×. A negative value means MiniLLM needs to save time or make more progress. Changing the request mix only affects timing. Grades and exact matches always include every held-out request for each task.

The separate `hindsight` check gives the competitors an unrealistic advantage. They can switch engines for free after seeing the responses, once per workload or once per request. It finds the highest total tokens divided by total seconds, keeping each engine's output and time together. It repeats the calculation for correct answers per second, even allowing the choice to depend on the grade. These are upper bounds for selection from these exact runs. Only the comparison against a single fixed engine counts toward the headline goal.

The `fp16_or_minillm` entry asks how much exact agreement a perfect fallback rule could buy on the original mix. Allow one free choice per request between the measured MiniLLM and FP16 replies, knowing both outputs and durations in advance. At the 2× throughput target, each reply contributes `1000 × visible_tokens / target_tokens_s − wall_ms` milliseconds to the budget. Start with the largest contribution on each request. Buy exact matches in order of the smallest reduction in budget until the total would go negative. A null count means that even the best combination misses the target. This bounds only a choice between those two recorded paths. A different verifier could change the tradeoff.

```bash
.venv/bin/python -m benchmarks.nvfp4.comparison.audit "$work/samples.json"
.venv/bin/python -m benchmarks.nvfp4.comparison.audit "$work/samples.json" --instructions 0.8
```

**How much does the workload matter?** The [mix check](comparison/mix.py) finds the smallest throughput ratio and smallest time budget per pass over every fraction of instructions from 0 to 1. A workload of 40% instructions and 60% math means four instruction requests for every six math requests. Each engine keeps its own output lengths. Even when both tasks exceed 2× separately, a mixture can fall short because longer replies change how much each task contributes to throughput.

```bash
.venv/bin/python -m benchmarks.nvfp4.comparison.mix "$work/samples.json"
```

The check repeats the search for both the weakest mixture and its fastest fixed competitor in each paired resample. It keeps the observed prompt distribution within each task. This stress test covers only the two timed tasks and the frozen engines. It leaves the primary benchmark and grades unchanged.

### Explain a holdout speed difference

Use exactly the policy and rival settings frozen before measuring fresh prompts. For example, these commands assume a `pool4` trial in `fresh.json` and the vLLM run with a shared NVFP4 head. Supply the two timed groups to the counter replay. The extra math prompts contribute to grading only. Keep the profile, replay and bandwidth measurements outside timed generation.

```bash
pick=pool4
other=v_ds_15_512_fp8_noasync_head_nv4_shared
for module in phases profile; do
    "$py" -m "benchmarks.nvfp4.$module" "${paths[@]}" "$work/fresh.json" \
        --policies "$pick" --fresh --out "$work/fresh-$module.json"
done
for module in recycling repair; do
    "$py" -m "benchmarks.nvfp4.diagnostics.$module" "${paths[@]}" "$work/fresh.json" \
        --policy "$pick" --fresh --out "$work/fresh-$module.json"
done
"$vp" -m benchmarks.nvfp4.comparison.rival_counts --path "$rival" \
    --variant noasync --length 15 --topk 512 --lm-head nv4 --shared-head \
    --out "$work/fresh-counts.json" "$work/competitors/$other".{fresh_instructions,fresh_math}.results.json
"$py" -m benchmarks.nvfp4.diagnostics.drivers --study "$work/study.json" \
    --phases "$work/fresh-phases.json" --profile "$work/fresh-profile.json" \
    --out "$work/fresh-drivers.json" "$work/fresh-counts.json"
"$py" -m benchmarks.nvfp4.bandwidth "${paths[@]}" --policy "$pick" --out "$work/read.json"
"$py" -m benchmarks.nvfp4.diagnostics.reuse "${paths[@]}" \
    --bandwidth "$work/read.json" --out "$work/reuse.json"
"$py" -m benchmarks.nvfp4.diagnostics.budget --study "$work/study.json" \
    --profile "$work/fresh-profile.json" --bandwidth "$work/read.json" \
    --reuse "$work/reuse.json" --out "$work/fresh-budget.json"
```

[The timing decomposition](diagnostics/drivers.py) separates wall time per pass (including amortized prompt cost), decisions per pass and visible tokens per decision. [The cost model](diagnostics/budget.py) holds the recorded workload fixed while changing one assumption, such as the number of decisions per pass or the time to read the weights.

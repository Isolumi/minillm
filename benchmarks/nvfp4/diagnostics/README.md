# Measuring the cost of a speculative pass

Start with the [build and calibration commands](../REPRODUCE.md). Reuse the shell variables and build directory. Run each command separately on an otherwise idle card.

## Follow a single change

The final policies need a second, smaller projection for the drafter. Fit it once on the same 60 development examples. Every timed request starts from its prompt IDs with no cached prefix.

```bash
probe() {
    local module=$1 file=$2
    shift 2
    "$py" -m "benchmarks.nvfp4.$module" "${paths[@]}" "$@" --out "$work/$file.json"
}
"$py" -m benchmarks.nvfp4.draft_basis "${paths[@]}" --out "$work/draft.safetensors"
probe check_prefill prefill --policy quick4
probe benchmark full --suite full --policies quick4 light4
probe benchmark reserve --suite reserve --offset 1 --policies quick4 light4
probe benchmark repeat --suite mix --offset 1 --policies light4 quick4
steps=(compact both4 stream4 rank4 tiled4 bucket4 fused4 light4 quick4)
probe benchmark race-a --suite mix --policies "${steps[@]}"
probe benchmark race-b --suite mix --offset 4 --policies \
    quick4 light4 fused4 bucket4 tiled4 rank4 stream4 both4 compact
"$py" -m benchmarks.nvfp4.report --fork "$fork" --out "$work/steps.json" \
    "$work"/race-{a,b}.json --steps "${steps[@]}"
```

The [prompt check](../check_prefill.py) compares first-token choices and KV contents. The [paired comparison](../report.py) measures adjacent changes. Compare the pass count as well as the time. A faster projection that ranks different candidates can require more passes.

## Measure the critical path

```bash
probe profile kernels "$work/full.json" --policies quick4
probe phases phases "$work/full.json" --policies quick4
probe host host --policy quick4 "$work/full.json"
CUDA_VISIBLE_DEVICES='' "$py" -m benchmarks.nvfp4.diagnostics.frontend --fork "$fork" \
    --trial "$work/full.json" --policy quick4 --out "$work/frontend.json"
"$py" -m benchmarks.nvfp4.comparison.monitor run "${paths[@]}" --policy quick4 \
    --trial "$work/full.json" --out "$work/sensors.json"
probe bandwidth bandwidth
probe diagnostics.reuse reuse --bandwidth "$work/bandwidth.json"
probe diagnostics.products products
probe diagnostics.context context
```

* [Phases](../phases.py) puts CUDA events around every draft and verification pass. [Profile](../profile.py) samples eight windows of eight passes to split the GPU work by operation. The proposal subtotals cover the five draft layers, the vocabulary projection, candidate scoring and planning. They partition the draft and search totals. Count each interval only once. Neither instrumented run sets the speed result.
* [Host](../host.py) compares normal readback with a replay that knows in advance when prompt copies occur and how many passes remain. Grouping up to 16 replays lets us estimate what eliminating host round trips might save. The replay does not know which tokens to select. It checks its output against the timed trial.
* [Frontend](frontend.py) exercises the existing Python request handler with the recorded replies. It verifies that chat formatting produces exactly the timed prompt IDs. The median of seven iterations includes request parsing, tokenization, decoding and response serialization. It excludes network transport, queueing, response storage and GPU generation.
* [Monitor](../comparison/monitor.py) checks clock, power and temperature readings in a separate run. On GPUs with a [cumulative NVML energy counter](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html), it divides the interval's energy by all visible reply tokens. This is device energy including idle draw during the measured interval. It excludes the host computer. [Bandwidth](../bandwidth.py) measures a large read and compares distinct weights with reusing one address. Effective weight bandwidth divides packed payload by elapsed time. It does not count traffic at the DRAM pins.
* [Reuse](reuse.py) tests memory pressure with [CUDA virtual memory mappings](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html) and `cuda-bindings` 13.3.1. Each experiment reads the same synthetic weight bytes from the same layout. The control maps separate 2 MiB allocations. The other configurations map many virtual pages to one physical allocation for the four-bit values, their scales, or both. Each projection must produce identical bytes in all four cases. Real Qwen weights differ from layer to layer, so these are diagnostic timings only. Pass the bandwidth report from the same build to select the staged kernels, QKV schedule and MLP layout for each scale width.
* [Products](products.py) runs both implementations on the same packed weights and synthetic activations. It converts the layout once and checks relative error before collecting CUDA event times. The comparison includes the products only. Full requests also need activation packing, nonlinearities, attention and output selection.

[Context](context.py) times all 36 attention calls on a synthetic chain with FP16 KV. It varies the prefix from 128 to 32,768 tokens and includes packing for the following projection. The paired and separate kernels must produce identical packed buffers. The FlashAttention control uses a lower-right causal mask, so it only works for this chain. Above 1,152 tokens these are kernel measurements outside the primary comparison's configured capacity.

The phase replay also groups passes by the number of decisions committed. A pass with one decision accepts no draft tokens. Prompt copies use their own group. Each group reports the median, p95 and p99 of summed GPU event times. Milliseconds per decision divides total GPU time by all decisions in the group, including stops. These are internal timings. The API returns the completed reply in a single response.

### What happens after a pause?

Keep each model in memory and turn off prefix reuse. The [idle probe](../comparison/idle.py) samples six questions from each workload by prompt length. For a one-token and a 32-token cap, it repeats a fixed warmup, waits 0, 250 or 5,000 ms in randomized order, samples GPU clocks with NVML and times the next request. The timer excludes the pause and the clock queries. Each engine must produce identical replies and stops across delays at each cap.

```bash
probe comparison.idle idle --policy pool4
"$vp" -m benchmarks.nvfp4.comparison.idle rival --path "$rival" \
    --variant noasync --length 15 --topk 512 --lm-head nv4 --shared-head \
    --out "$work/idle-v.json"
```

Use the same vLLM installation and checkpoint directory as in the [runtime comparison](../REPRODUCE.md). Check that both input digests match. Compare paired differences within each runtime. Clock samples describe the machine during this experiment. A five-second pause may leave the GPU in a high power state.

For a longer pause add `--minute` to either command and choose a new output file. The probe sends six one-token requests on a single prompt after zero and 60 seconds of inactivity. The second trial disables clock polling. Look at the first request after the pause and how quickly later calls recover. This isolates a possible startup cost in a loaded process. It does not include model loading or compilation.

### How much is one more accepted token worth?

Use the selected policy and the exact trial recorded in the comparison report. The [budget calculation](budget.py) first reconstructs the observed wall time. It then changes one mean at a time, holding prompt cost, stop behavior and reply lengths constant.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.budget --study "$work/study.json" \
    --profile "$work/kernels.json" --bandwidth "$work/bandwidth.json" \
    --reuse "$work/reuse.json" --out "$work/budget.json"
```

The read-rate scenarios ask what would happen if each packed projection took exactly as long as reading its weights and scales once at the measured sequential read rate. The calculation ignores extra traffic and overlap. A real kernel still needs to compute, and a real request must take an integer number of passes.

The `precision` table compares the pass budget for twice the fastest measured primary token rate with the cost of streaming Qwen's 6,945,767,424 decoder projection weights once. Each FP16 weight uses two bytes, FP8 one, and each group of 16 NVFP4 weights uses eight bytes plus one scale byte. The estimate keeps prefill and treats every other part of decode as free. Compare this optimistic rate with the measured result at each precision. The bandwidth probe does not measure the model's physical DRAM traffic.

## Vary the proposals

```bash
probe diagnostics.widths widths
probe headroom room --policy quick4 "$work/full.json" --widths "$work/widths.json"
probe diagnostics.trees trees --suite mix
probe diagnostics.paths paths --suite mix
probe forced forced --policies compact target4 draft4 both4 quick4 \
    --reference "$work/fp16-full.json" --check "$work/pair-full.json"
```

[Widths](widths.py) holds the committed prefix and the first 16 tree nodes fixed. It adds siblings to the same ancestors and checks that the hidden vectors, selected IDs and cache for common nodes are identical. The timed block includes the target head and writing the draft features. It excludes proposal construction, commit and readback.

[Headroom](../headroom.py) runs the drafter at every possible starting position on each recorded reply. It follows matching edges until the first miss. The fixed-width replay shows how many passes each tree would save for free. [The cost model](prices.py) then interpolates measured verification times by prefix length and holds the other costs at the original per-request mean. The oracle can choose a different width at every position using future matches. It gives an optimistic estimate for these proposals. It cannot run online.

[Trees](trees.py) measures complete requests at 16, 32, 48 and 64 slots. A slot includes the root, which is already known. To reserve 64 positions for verifier scratch, all variants in this diagnostic warm up with a 96-token limit. The timed prompts retain their 512-token limit. The 16-slot path caps prompt copies at 15 guesses. The 32-slot diagnostic checks the compact planner's accepted path as well as the reply. [Paths](paths.py) compares sibling branches with a single parent-conditioned chain. Its independent control computes the same candidate set, then removes the parent-dependent score before ranking tree edges. Every run checks all emitted tokens and stop IDs.

[Forced replay](../forced.py) substitutes the FP16 decision just before the path walk. The draft and all target projections still run. This holds the text fixed across numerical policies to separate changes in acceptance and pass cost from changes in what Qwen says.

## Keep Qwen fixed and change the draft model

The [DSpine experiment](../spine.py) uses [Tencent's causal draft checkpoint](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16/tree/bdf1fb7373e72ef19139f66b4b259b9cac49bee6). Fit the Qwen and DSpark projections above first. Download only weights and configuration. The loader checks the file digests, feature layers, mask token and causal attention flag.

```bash
.venv/bin/hf download tencent/Qwen3-8B-DSpine-b16 \
    --revision bdf1fb7373e72ef19139f66b4b259b9cac49bee6 \
    --include config.json model.safetensors --local-dir "$work/spine"
"$py" -m benchmarks.nvfp4.spine_basis "${paths[@]}" --out "$work/spine.safetensors"
"$py" -m pytest -q tests/test_nvfp4_spine.py tests/test_nvfp4_widths.py
probe benchmark change-draft --suite mix --policies quick4 spine4
probe headroom spine-room --policy spine4 "$work/change-draft.json" --widths "$work/widths.json"
probe diagnostics.trees spine-widths --policy spine4 --suite mix
```

* `quick4` uses DSpark with 15 predictions and a 512-token shortlist at each depth.
* `spine4` uses one known token and 31 predictions. This extrapolates the b16 checkpoint beyond its training block size. The learned bridge passes the previous position's predicted features to each new position at every draft layer. At the last bridge the planner scores each possible parent separately. A rank-1,536 projection proposes 128 candidates per position. We fit it once on 60 development prompts.
* Both versions verify 32 rows. A deeper path leaves fewer slots for alternatives. The 98,304-ID proposal vocabulary is shared. The target's full output vocabulary, weights, prompt path and verification kernels stay fixed. Compare the token sequences including stop IDs, then compare time and accepted path lengths. A change of proposer alone should preserve every target decision.

### Memory and prefill

The [multi-policy benchmark](../benchmark.py) loads every variant before timing begins. It warms up on one CUDA stream and gives the draft graphs one [memory pool](https://docs.pytorch.org/docs/stable/notes/cuda.html#sharing-memory-across-captures) and the verifier graphs another. Each policy keeps its own graphs. A verifier can read the draft's output without reusing its workspace.

Run these variants one at a time. They already share the KV cache, and a replay can overwrite scratch space used by another graph in the same pool. Read the result before starting the next request. For the single-engine memory footprint, launch just the selected policy.

```bash
probe diagnostics.footprint memory "$work/change-draft.json"
probe diagnostics.footprint memory-pool --policy pool4 "$work/pools.json"
probe diagnostics.prompt prompts
```

[Footprint](footprint.py) records the allocator before and after discarding matrices needed only by comparison policies. It then captures the DSpine graphs and checks every output, stop and pass length from the initial 320 requests. PyTorch can reserve more memory than the live tensor bytes. The device-wide free-memory counter also includes costs outside PyTorch. The preparation and capture times assume a warm filesystem and prebuilt binaries.

For a calibrated run, the [loader](../engine.py) allocates the four decoder projections per layer and loads the fitted weights directly. It checks independent checkpoint and calibration files concurrently. The FP8 prefill scale retains the original FP16 peak divided by 448. Undoing that division and rounding to FP16 recovers the original range for the calibration check. [Tests](../../../tests/test_nvfp4_loading.py) cover every positive finite FP16 peak, a corrupted shard and a mismatched weight range. Local quantization still reads and packs the original weights.

For a policy with prompt graphs, configuration time includes building one graph per supported length. The report breaks out that cost and times decode graph capture separately. Add preparation, configuration and decode capture to estimate setup. Each run starts with cached weights and compiled extensions on disk.

The final replay changes only prompt processing. It compares ordinary execution, fused kernels and graph replay on the same prompts. Each path must produce the same first ID. The estimate for how many requests recover the setup cost includes prompts outside the capture range, which save zero time. Compare with fused kernels to isolate the value of replay itself.

[Prompt profiling](prompt.py) uses one cold logical prompt at each length. It measures seven synchronized requests through the first token and profiles three more calls separately. The GPU times include split reductions in the corresponding projections. The final interval includes the first token and the initial draft cache.

The [server loader](../runtime.py) reads Qwen from the five verified checkpoint shards. It converts one transformer layer at a time to FP16, packs its FP8 projections and releases the temporary weights. While the GPU packs Qwen, CPU workers check the draft and calibrated files. The benchmark still builds the original reference model so we can compare the resulting weights. Use the `server_load_seconds` field from the deployed [loopback test](loopback.py) for server startup. Keep that time separate from throughput after warmup.

### Can a prompt graph slow down decode?

The [standalone CUDA test](graph_upload.cu) needs no weights or PyTorch. A probe graph runs 384 tiny kernels in sequence. Time the same probe before and after uploading two other graphs. Launch the second upload first, then the first. The three graphs write separate markers, which the program checks outside the timer.

```bash
nvcc -std=c++17 -O3 -arch=sm_120a benchmarks/nvfp4/diagnostics/graph_upload.cu \
  -o "$work/graph-upload"
"$work/graph-upload" 1
"$work/graph-upload" 384
```

Each command starts a separate process. The table shows GPU microseconds per probe replay on one RTX 5090 with CUDA 13.5 and driver 620.85.02. Each cell is the median of 31 CUDA event measurements of 16 consecutive replays, after four warmup rounds.

| Nodes in each upload | Before upload | Both uploaded | Second ran | First also ran |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 182.4 | 182.4 | 182.4 | 182.4 |
| 384 | 182.4 | 226.8 | 226.7 | 182.4 |

In the [engine](../prefill.py), the first explicit upload was a 192-token prompt. Replaying it once during startup saved 130 µs per decode pass across 320 requests. Putting the 16- or 96-token graph first in the upload queue moved the effect to that graph. The synthetic and model experiments measure different workloads. Treat this as a check for this CUDA stack and repeat it when changing drivers.

### Time a local HTTP request

```bash
probe diagnostics.loopback private --trial "$work/change-draft.json"
probe diagnostics.loopback chat --prompt 'Which NBA team is based in Toronto?' --limit 32
```

[Loopback](loopback.py) uses the existing Responses API with a temporary DSpine runner in an isolated process. One client sends JSON over a private Unix socket and keeps the connection open. Each request has storage disabled. The timer covers client JSON encoding through parsing the reply. The nested generation timer includes the GPU work. Subtracting it leaves HTTP, scheduling, formatting, tokenization and response handling. This excludes network distance, concurrent requests and process startup.

The trial form reconstructs all 320 prompts, checks their token IDs, and requires the original tokens, stops, accepted paths and prompt copies. The single-question form prints the reply. Neither changes the normal MiniLLM server.

## Run whole requests at longer contexts

[The length sweep](../comparison/span.py) uses synthetic order numbers and six-digit pickup codes. For each prompt budget, eight queries ask for one code and eight ask for twelve. The requested keys stay the same as the table grows and move through the prompt. Two independent requests cap output at 1 and 128 tokens, alternating their order. The first gives a wall-clock measurement through one visible token. On the longer runs MiniLLM also records first-token time, decisions per pass and decode milliseconds per pass. The grader extracts digit runs and checks each position and the full list in order. Include the optional FP16 and FP8 controls to separate failures common to all four configurations from changes with the lower precision path. The report also counts exact reply and stop matches against both controls.

```bash
span=benchmarks.nvfp4.comparison.span
"$py" -m "$span" stage --out "$work/span-inputs.json"
for policy in spine4 reference compact; do
    "$py" -m "$span" run "${paths[@]}" --policy "$policy" --out "$work/span-$policy.json"
done
"$vp" -m "$span" rival --path "$rival" --variant noasync \
    --data "$work/span-inputs.json" --out "$work/span-rival.json"
"$py" -m "$span" report --out "$work/span-report.json" \
    --reference "$work/span-reference.json" --compact "$work/span-compact.json" \
    "$work/span-spine4.json" "$work/span-rival.json"
```

### Split attention on long prefixes

```bash
probe diagnostics.split split --paired "$work/span-spine4.json"
```

[The split variant](split.py) divides committed key and value tiles among 32 thread blocks per KV head. Each block shares its tiles across all 32 queries and their four grouped heads. A second kernel merges the partial softmax results with a short suffix containing the ancestors of the current node. Its boundary depends on the absolute query position so regrouping the same tokens into different speculative passes leaves the computation unchanged.

The extra reduction and buffer traffic can outweigh the savings for short contexts. This diagnostic also changes floating-point order. It counts whole replies that agree with the regular kernel and independently checks every selected token and stop against a contiguous causal replay with the split kernel. Compare pass times, wall times and task scores separately.

The default sweep reserves 8,320 positions plus MiniLLM's 32 scratch slots. Add `--longest 16384` to all four commands for a larger run. The short-context comparison retains its original 1,152-position limit. Keep these results separate from the primary ratio. Prompt copying is useful on this synthetic task, and neither code lookup nor one warm launch represents general long-context quality.

### Find the attention crossover

```bash
probe diagnostics.scaling scaling
probe diagnostics.scaling scaling-ahead4 --policy ahead4
```

The `run` and `scaling` commands accept any DSpine policy. Reuse the same choice throughout a comparison. For example, the second scaling run uses the adaptive planner, compact scales and early gate reads from `ahead4`. The split run reads the policy directly from the paired file.

[The four-way trial](scaling.py) keeps FP8 prefill for every run. It turns prefix splitting on and off independently in the five DSpine layers and the 36 Qwen layers. At each prompt length it rotates the four configurations across eight twelve-key queries. Changing only the draft must preserve every reply and stop ID.

CUDA events measure every pass in a separate replay. For the first two eligible requests at each length, a second replay traces the first six passes without prompt copies. The target attention time covers the attention kernels. The normal kernel also packs its output, while split attention packs the output separately. Compare whole-pass times when deciding which to use. These diagnostic graphs carry timing events, so use the ordinary benchmarks for throughput.

### Can we share more reads without changing Qwen's attention values?

Run these after building `rows.so` and fitting the [two draft checkpoints](../REPRODUCE.md#specialize-the-mask-embeddings-by-draft-position).

```bash
probe diagnostics.scaling grouped-table --policy token_table4 --grouped
probe diagnostics.scaling grouped-mask --policy mask4 --grouped
probe diagnostics.scaling grouped-8k --policy mask4 --grouped --wall-only --extra-queries 64
```

The ordinary [attention kernel](../verify.cuh) assigns four warps to a pair of query positions. Each warp works on a different part of the prefix. The [grouped kernel](rows.cu) puts two warps working on **the same part of the prefix** in one block. They read the same keys and values for two different pairs, with L1 caching enabled. Each query still reads only its own ancestors. A second kernel merges the four partial softmaxes in the original order and packs the inputs to the output projection. That launch and 2.06 MiB of temporary storage cost time, especially at short prefixes.

Compare `grouped_target` with `normal` and `grouped_both` with `split_draft`. Each comparison holds the draft fixed and requires identical reply IDs, stops, accepted path lengths and prompt-copy flags. The [kernel test](../../../tests/test_nvfp4.py) compares the packed values, scales and projected results on forked and linear paths. Splitting the draft alone can change the number of passes.

The 8K check uses 64 additional queries and leaves CUDA events out of the graph. Each row stores request time, decode time and number of passes. The intervals resample whole requests in pairs 10,000 times, keeping every outlier. A ratio above one means the new layout took less time. To check another prefix budget, supply `--longest 4096` or a smaller budget from the original sweep.

### Can the CPU cause a long decode step?

The [prompt-copy rule](../../forktree/engine.py) looks for the last eight reply tokens in the prompt. The original dictionary allocates a tuple and often a list for each token position. Full Python collections can run between prefill and the first draft. They show up in wall time per decode pass, even if the GPU kernels are unchanged.

For prompts of 512 tokens or more, the experimental NVFP4 runner searches one packed array of token IDs instead. It accepts only token-aligned matches, keeps overlapping occurrences and applies the same tie breaker as the dictionary. The [tests](../../../tests/test_forktree.py) include long repeated runs and byte patterns that look like a token at the wrong alignment.

```bash
for length in 4096 8192; do
    args=(--policy mask4 --grouped --wall-only --longest "$length" --extra-queries 64 --trace-gc)
    probe diagnostics.scaling "dict-$length" "${args[@]}" --reference-index
    probe diagnostics.scaling "packed-$length" "${args[@]}"
done
```

Compare the same layout in the two files. The `collections` list records the request index, layout and duration of full collections that occur during generation. The default garbage collector stays enabled. The speed ratios within a file always use its own normal layout as the denominator for speed.

## Which token ended the accepted path?

Run the [confidence replay](confidence.py) on the two draft models with identical target weights. The replay walks each reply one causal chunk at a time. It checks the actual target decisions, then computes a full FP32-output vocabulary projection on the same hidden states. A probability here is the dense softmax probability of the token that won in the engine. The margin compares that token with its highest-scoring alternative. The offline pass neither samples tokens nor enters the timed comparison.

```bash
probe benchmark paired --suite mix --policies quick4 spine4
probe diagnostics.confidence confidence "$work/paired.json"
```

Each pass of length `n` contributes `n-1` accepted draft tokens and one target decision. The target decision at the end of a reply consumes no further draft slot. The same applies to a tree that reached its maximum depth. Count those boundaries, prompt-copy decisions and genuine misses separately. Depth, score, token type and vocabulary coverage are different views of the same remaining decisions.

## How much changes with a full FP16 target?

[The FP16 control](fp16.py) runs the same proposal models against Qwen's original checkpoint loaded as FP16. It uses the dense FP16 head for every row, including the first token. The verifier uses ordered FP16 attention and PyTorch linear layers. Its speed includes a different set of kernels. This is a diagnostic for the combined cost of that path.

```bash
probe diagnostics.fp16 half --proposal quick4 --suite mix
probe diagnostics.fp16 halfspine --proposal spine4 --suite mix
probe diagnostics.fp16 half-check --replay "$work/half.json" "$work/halfspine.json" "$fork/reference.json"
```

The replay packs a single causal chain into each group of 32 rows. It checks every decision on the original prefixes, including each stop token. Tree predictions must agree with their own linear replay. A one-row FP16 reference can round differently from a 32-row matrix multiply. Count those disagreements separately from differences after quantization.

### Can a second model save full-precision passes?

The [redraft experiment](redraft.py) borrows an idea from [PivotDraft](https://arxiv.org/abs/2612.18073). A cheaper version of Qwen checks a draft, then DSpine proposes a continuation from the last predicted token. The full FP16 model checks the predicted path and its continuation together. Only that last pass can emit tokens.

Build the calibrated four-bit weights and fitted DSpine proposal first. The two models occupy the same GPU and share the committed KV prefix. The preview writes into scratch positions after that prefix and advances its own cursor. FP16 replaces the scratch rows it uses before committing a path.

```bash
probe diagnostics.redraft redraft-mix --suite mix
probe diagnostics.redraft redraft-reserve --suite reserve --offset 1
probe diagnostics.fp16 redraft-check --replay "$work/redraft-mix.json" "$work/redraft-reserve.json"
```

* `halfspine` uses the original FP16 verifier. `fused` combines Q/K normalization, rotation and KV writes while keeping Q, K and V as separate FP16 products.
* `once` adds one NVFP4 preview capped at 19 decisions. `twice` adds two, capped at 13 and 25 cumulative decisions. The last preview token becomes the root of the continuation. The entire verification tree still has 32 rows.
* `guarded` replaces up to three leaves at the end of that tree with runner-up tokens. It uses the smallest gaps of at most 0.5 logits along the preview path. An alternate can see only its own ancestors and itself.

The benchmark fails if any output or stop changes relative to `halfspine`. The replay then checks that common sequence against an independent linear traversal of FP16. For each variant, divide total decode time by committed decisions. A longer path helps only if it repays the extra GPU work.

On 320 screening prompts, `guarded` reduced the number of full FP16 passes from 9,692 to 4,859. Time per pass rose from 12.30 to 18.65 ms, including the previews. End-to-end throughput rose from 455 to 592 visible tokens/s. On 160 reserve prompts it rose from 430 to 571. One preview was faster on math in both sets.

All five variants agreed on every reply and stop. The 32-row linear replay matched all 89,653 decisions. The one-row FP16 runner matched **426 of 480** complete replies and stops. Changing the matrix shape and attention implementation can change rounding even within FP16.

### Which part of inference changes the decisions?

The [precision replay](precision.py) feeds the original FP16 reply to each target one causal block at a time, including the stop decision. It stores each prompt's KV on the host so both prompt paths can use all three decoders without loading two complete models at once. The 320 initial prompts need about 4.4 GB of extra host memory. This is a correctness experiment. It has no timed generation.

```bash
probe diagnostics.precision attribution --policy pool4 --reference "$work/fp16-full.json"
# Use the independently generated FP16 replies on the fresh prompts.
probe diagnostics.precision fresh-attribution --fresh --policy pool4 \
    --reference "$work/fp16-fresh.json"
```

The first part of each route name describes prompt processing. The second describes the decoder. For example, `fp16_nvfp4` starts from the unquantized prompt's KV and uses the selected NVFP4 target for later decisions. `fp16_dense` runs the full FP16 output matrix on those same NVFP4 hidden states. On FP16 prompts the first token always comes from the original dense head. On FP8 prompts the NVFP4 route also uses its usual first-token selector. The two FP8 prompt paths must produce identical KV bytes.

Compare each route with the one-row FP16 reference. Even `fp16_fp16` can disagree because the verifier processes blocks of 32. Count first-token differences separately. At each later prefix, a change can fix an earlier disagreement, break an agreement or change one wrong answer to another. The paired intervals resample whole prompts. These counts say where numerical differences matter on **fixed reference prefixes**. To measure actual task quality and identical replies, use independent generation.

### Could a second verifier recover the FP16 reply?

The [fallback replay](fallback.py) makes two passes over the same reference prefixes. It first measures how far the actual draft would advance if the verifier always picked the FP16 reference token. A separate causal replay compares the four-bit verifier’s choices to those reference tokens. It uses the dense FP16 output matrix on the four-bit hidden states to find the logit gap between each chosen token and its strongest alternative. A negative gap means the shortlist missed the dense winner.

```bash
probe diagnostics.fallback fallback --policy pool4 --reference "$work/fp16-full.json"
probe diagnostics.fallback fresh-fallback --fresh --policy pool4 \
    --reference "$work/fp16-fresh.json"
```

Add `--fallback "$work/fallback.json"` to the [budget calculation](#how-much-is-one-more-accepted-token-worth) for the same workload. A pass is flagged if **any** committed token has a gap below the threshold. Count errors by token, but pay for a second verification once per flagged pass. Several errors can land in the same pass. Every stop decision counts.

The estimate gives the second verifier a correct first token, perfect reference KV and the ability to repair every decision in a flagged pass. It charges only one read of the FP16 decoder matrices at the measured streaming rate. The oracle flags only passes containing a disagreement. The advance oracle can even skip the original pass on those occasions. These scenarios use the true future path. They measure the opportunity for whole-pass rechecks. They cannot establish exact decoding speed or rule out a different correction algorithm.

## Would it help to switch drafters?

Save the slot numbers reached at every possible prefix of each reply. The two files must come from the same trial with identical returned token IDs and stops.

```bash
probe headroom quick-room --policy quick4 --paths "$work/quick-slots.json" "$work/change-draft.json" --widths "$work/widths.json"
probe headroom deep-room --policy spine4 --paths "$work/deep-slots.json" "$work/change-draft.json" --widths "$work/widths.json"
"$py" -m benchmarks.nvfp4.diagnostics.routing --trial "$work/change-draft.json" \
    --widths "$work/widths.json" --out "$work/routing.json" \
    "$work/quick-slots.json" "$work/deep-slots.json"
```

[The joint replay](routing.py) first picks the faster measured drafter for each whole request. Then it works backward from each reply's end to find the cheapest sequence of passes. One calculation can switch drafters, another can also change verifier width. They assume advance knowledge of each match, no overhead for switching, and free upkeep of the second drafter's cache. These optimistic estimates help decide whether a real routing experiment is worthwhile.

## What if the reply fills the cache?

With the larger context allocation, both attention graphs share the same KV buffers. A short prompt starts with ordinary attention. When a pass begins with at least 1,152 cached positions, the verifier switches to the pipelined graph. The newest selected token is still waiting to enter the cache, so the threshold counts the prompt plus all but that token.

```bash
probe diagnostics.long_requests long-output --growing
probe diagnostics.long_requests long-output-dual --growing --dual
```

The [long-request test](long_requests.py) adds four short prompts that ask for long lists. It alternates the order of the two runs, initializes unused cache entries differently, and checks IDs, stop reasons, pass lengths, lookup decisions and committed KV data. These synthetic prompts exercise the transition. They can be much easier to predict than ordinary replies.

## When prefill dominates the request

[Four-bit prefill](prefill4.py) tests whether the calibrated decoder weights can also speed up the prompt. It converts their layout once for PyTorch's native `scaled_mm`. The CUDA encoder writes each prompt row in the new layout, including scale tiles for incomplete groups of 128 rows. Padding rows go only to the matrix product. Every attention call still sees the true prefix length.

```bash
probe diagnostics.prefill4 paired-prefill --mode adjusted --suite mix
probe diagnostics.prefill4 short-raw --mode raw --longest 1024
probe diagnostics.prefill4 long-adjusted --mode adjusted --longest 8192
probe diagnostics.prefill4 long-split --mode adjusted --longest 8192 --split
probe diagnostics.prefill4 both-split --mode adjusted --longest 8192 --split --split-draft
```

The `raw` control uses the decode activation ranges. Check the down projection of layer 7 (array index 6). Position zero in the prompt can produce much larger activations than later tokens. On the development prompts its FP16 peak was 10,728, while the decoder range extended to 28.16. Saturating that input damaged long-prompt retrieval.

The `adjusted` mode observes FP16 projection inputs on the original 60 development prompts with no continuations. It raises each activation ceiling to at least 1.5 times the observed maximum. The `seventh` and `mixed` modes keep layer 7 or the initial seven layers in FP8. These are different numerical targets. The short test alternates each with ordinary FP8 prefill. The long test checks the generated tokens against contiguous verification under the same numerical settings. Report position-level and whole-answer correctness separately.

The `--split-draft` flag applies the same idea to DSpine's five layers. All four query heads at each of 32 positions share KV tiles. Each block covers one of 32 partitions of the causal prefix. A second kernel merges the partial outputs using their softmax normalizers. The draft and verifier graphs run in sequence and reuse the same buffers.

Compare `both-split` to `long-split` to isolate the proposal change. Check all returned IDs and stops. The tree shape and number of passes are free to change, and the target computation is fixed.

### Check how sensitive the long-prompt result is to the examples

Eight twelve-key queries give only eight independent observations at each length. To check another 64, add `--longest 8192 --extra-queries 64` to the `span stage`, `span run`, `span report` and `diagnostics.prefill4` commands. Use fresh result paths. For `span rival`, pass the new staged file and the same length. This tests just the twelve-key cases at the selected length and starts with new query seeds after the first eight. Keep all twelve positions together when resampling queries.

## Could zeros save a weight read?

```bash
probe diagnostics.density density "$work/change-draft.json"
```

[Density](density.py) counts both signs of four-bit zero and the fraction of groups that already have at least two zeros per four weights. It also inspects the actual packed input to each down projection in the same 64 passes as the kernel profile.

A column of the down projection is shared by all 32 rows. To skip a whole 64-channel tile exactly, every input activation in those channels has to be zero for every row. Compare that fraction with what one would see by looking only at the root or by knowing the accepted path in advance. The one-percent column of the report allows deleting groups up to one percent of the layer's total squared input norm. This is a measure of concentration. Any approximate pruning still needs speed and quality measurements.

## Can the next draft run during verification?

```bash
for policy in spine4 pool4 retimed4; do
    probe diagnostics.overlap "overlap-$policy" --policy "$policy"
    probe diagnostics.anticipate "anticipate-$policy" --policy "$policy"
done
```

[HeadStart](https://arxiv.org/abs/2612.06227) predicts several possible verification outcomes before the target finishes. [DStream](https://arxiv.org/abs/2612.46599) refines its predictions as deeper features arrive. These two local tests use **one** continuation and no refinement. For `retimed4`, first [prepare the trained draft and its mask embeddings](../REPRODUCE.md).

[Overlap](overlap.py) saves a pair of consecutive passes. The draft receives the exact next root and committed prefix in advance. The verifier still pays for the projections that prepare draft KV. It writes them to separate storage. One CUDA graph runs the work sequentially. The others start drafting in a second stream after a specified number of verifier layers. Both the candidate tree and the verification choices must match the sequential run.

Choose the same policy in both probes. With `pool4` and `retimed4`, the first layer reads precomputed QKV rows. The zero-layer measurement forks before this lookup. Later measurements start the draft when the next layer begins normalizing its input.

If overlap saves `s` milliseconds and a failed guess costs a fresh `d`-millisecond draft, the required hit rate is `1 − s/d`, ignoring predictor cost. The released draft reads target layer indices 1, 9, 17, 25 and 33. Launching earlier than the end of layer 34 also requires predicting some context features.

[Anticipate](anticipate.py) applies Qwen's final normalization and the same output projection to intermediate states. It walks the current tree using the tentative verifier choices. A hit requires both the correct last slot and the token that starts the next pass. Only consecutive model-drafted passes count. The prediction never affects generation. This measures an untrained predictor on development prompts. It cannot tell us how well a trained multi-branch predictor would work.

## Separate faster passes from longer steps

After [grading the trials](../REPRODUCE.md#grade-separately), use the exact MiniLLM trial in that report to generate the phase and profile replays. Pair it with [vLLM's matching counters and fixed replies](../REPRODUCE.md#compare-draft-progress-on-identical-text). Repeat the same vLLM arguments for measurement and both replays, including any output projection change.

```bash
probe profile selected-profile "$work/change-draft.json" --policies spine4
probe phases selected-phases "$work/change-draft.json" --policies spine4
probe forced same --policies compact target4 draft4 both4 quick4 spine4 \
    --reference "$work/fp16-full.json" --check "$work/pair-full.json"
"$py" -m benchmarks.nvfp4.diagnostics.drivers --study "$work/study.json" \
    --profile "$work/selected-profile.json" --phases "$work/selected-phases.json" \
    --out "$work/drivers.json" "$work/rival_counts.json" \
    --forced "$work/same.json" "$work/v-forced.json"
```

[The decomposition](drivers.py) multiplies decisions per pass relative to the competitor by the ratio of wall times per pass. A small correction accounts for the first token and terminal decisions. Both wall times include amortized prefill. The separate `same_replies` calculation fixes every generated ID, including stops. It compares only progress on the identical FP16 text. The replay times include diagnostic overhead.

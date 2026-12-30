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
"$py" -m benchmarks.nvfp4.comparison.monitor run "${paths[@]}" --policy quick4 \
    --trial "$work/full.json" --out "$work/sensors.json"
probe bandwidth bandwidth
probe diagnostics.products products
probe diagnostics.context context
```

* [Phases](../phases.py) puts CUDA events around every draft and verification pass. [Profile](../profile.py) samples eight windows of eight passes to split the GPU work by operation. Neither instrumented run sets the speed result.
* [Host](../host.py) compares normal readback with a replay that knows in advance when prompt copies occur and how many passes remain. Grouping up to 16 replays lets us estimate what eliminating host round trips might save. The replay does not know which tokens to select. It checks its output against the timed trial.
* [Monitor](../comparison/monitor.py) checks clock, power and temperature readings in a separate run. [Bandwidth](../bandwidth.py) measures a large read and compares distinct weights with reusing one address. Effective weight bandwidth divides packed payload by elapsed time. It does not count traffic at the DRAM pins.
* [Products](products.py) runs both implementations on the same packed weights and synthetic activations. It converts the layout once and checks relative error before collecting CUDA event times. The comparison includes the products only. Full requests also need activation packing, nonlinearities, attention and output selection.

[Context](context.py) times all 36 attention calls on a synthetic chain with FP16 KV. It varies the prefix from 128 to 32,768 tokens and includes packing for the following projection. The paired and separate kernels must produce identical packed buffers. The FlashAttention control uses a lower-right causal mask, so it only works for this chain. Above 1,152 tokens these are kernel measurements outside the engine's supported range.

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

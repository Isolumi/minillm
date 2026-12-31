# Reading the measurements

The [locked comparison](../holdout.json) fixes the models, prompts, engine settings and scoring rules. [Reproduction steps](../REPRODUCE.md) describe the controls and the [main results](../README.md) explain which numbers matter.

Use the fresh comparison for the speed claim. Development, screening and reserve runs helped choose the configuration. Kernel replays isolate individual operations. Hindsight calculations and projected savings describe possibilities and do not count as measured speedups.

The [paired columns](samples.json) are in request order. An answer ID of zero means every generated token and the stop match FP16 on that request. IDs only compare replies to the **same** request. To check the result from the repository root, run

```bash
samples=benchmarks/nvfp4/evidence/samples.json
.venv/bin/python -m benchmarks.nvfp4.comparison.audit "$samples"
.venv/bin/python -m benchmarks.nvfp4.comparison.mix "$samples"
```

Names inside the files identify individual trials. The [experiment notes](controls/settings.json) describe many of those variants. A shared name such as `prompt_tiles4` identifies the same decoder policy across runs. A run can have its own load state, request order and clock conditions.

## Start here

- [Timing, task grades and exact replies across runtime families](study.json)
- [Per-request values for checking the published rates without sharing user or model text](samples.json)
- [Paired uncertainty, the budget at 2× and the cost of matching FP16](analysis.json)
- [Lowest speed ratio across mixtures of instructions and math](mix.json)
- [SPEED-Bench, code and reading comprehension on independent prompts](transfer.json)
- [Fresh timings for additional XPress configurations](other-xpress-settings.json)
- [Compare both three-bit targets with the same frozen family leaders](secondary-panel.json)
- [Separately frozen three-bit MLP experiment on the same new prompts](three-bit-check.json)

## How much comes from each optimization?

- [Pass count, pass time and estimated savings on the fresh workload](costs/fresh.json)
- [Pass count and pass time on the original workload, including same-prefix controls](costs/initial.json)
- [GPU time, wall time, memory footprint, first token, host costs and idle behavior](costs/phases.json)
- [GPU trace, counter replay and fixed-prefix control for the leading vLLM setting](costs/competitor.json)
- [Which tokens end the accepted path and how often they already occurred](costs/token-source.json)
- [Greedy causal replay, dense output checks and language modeling](costs/precision.json)

## What else ran on the GPU?

- [Short configuration screens and their timings](controls/pilots.json)
- [Full comparison settings and experiment notes](controls/settings.json)
- [Numerical checks for alternate projection implementations](controls/comparisons.json)
- [TensorRT Edge-LLM tree settings and independent engine rebuilds](controls/edge-trees.json)
- [TensorRT-LLM draft rotation checks](controls/dflash-rope.json)
- [Additional engines, tree widths, vocabulary choices and candidate variants](controls/variants.json)
- [Copying and scheduling on the early screens](controls/overlap.json)

## Can the verifier read less data?

- [Precision controls, paired attention and layout checks](verifier/attention.json)
- [Estimated read costs, scale compression and matrix layouts](verifier/bandwidth.json)
- [One MLP weight change at a time on common development positions](verifier/sensitivity.json)
- [Three-bit loads, calibration and generated instruction checks](verifier/packing.json)
- [MLPs with one eight-value codebook](verifier/three-bit.json)
- [Codebook choices and activation correction on development prompts](verifier/codebooks.json)
- [How many distinct values the calibrated verifier actually uses](verifier/entropy.json)
- [Early verification and FP16 redrafting, including replay checks](verifier/fp16-preview.json)
- [Exact prefixes and strict task scores for eight decoder variants](verifier/agreement.json)
- [Rebuild both three-bit codebooks and check the loader](verifier/two-tables.json)
- [Interleaved three-bit and four-bit screening runs, replay and HTTP](verifier/three-bit-screen.json)
- [Compare six-bit and eight-bit scales for the single 1/4/6/7 MLP codebook](verifier/scales-1467.json)
- [Sweep four-bit projection reads without changing the weights](verifier/four-bit-read.json)
- [Confirm striped three-bit storage in the integrated kernels](verifier/dual-striped.json)
- [Compare three-bit column orders on the single codebook](verifier/single-striped.json)
- [Verify the long-reply switch in the full deployed runner](verifier/transition.json)
- [Verify the new fixed table refit on all 72 matrices](verifier/single-calibration.json)
- [Grade the fixed table and audit all accepted IDs under causal replay](verifier/fixed-replay.json)
- [Rank SM120 four-bit tile orders with the rest of the verifier present](verifier/projection-graph.json)
- [Check the fixed table on long replies and replay short requests over HTTP](verifier/fixed-api.json)
- [Attribute per-pass savings to gate, up and down projections on both three-bit targets](verifier/cost-three.json)
- [Compare L2 prefetch spans on frozen graphs and complete requests](verifier/prefetch-graph.json)
- [Test two-bit distortion with fixed FP16 prefixes before packing a verifier](verifier/two-bit-screen.json)
- [Fit weights against the actual FP4 activation grid and check held-back development positions](verifier/activation-fit.json)
- [Confirm striped weight access and prefetch on complete replies](verifier/staged-reads.json)
- [Retest calibration changes on the FP16 prefixes of 480 requests](verifier/forced-activation.json)
- [Isolate prompt saturation when fitting decode-only weights](verifier/ranges.json)
- [Restore the exact four-bit instructions from the winning prototype](verifier/staged-release.json)
- [Localize activation regression failures to specific down projections](verifier/isolated-weights.json)
- [Check filtered weight fits against the same 480 reference continuations](verifier/forced-filter.json)
- [Check layer 7 in isolation against 480 FP16 continuations](verifier/forced-layer7.json)
- [Separate gate and down instruction changes inside the verifier](verifier/isolated-kernels.json)
- [Check the fixed MLP from calibration files through the deployed API](verifier/rebuild-fixed.json)
- [Compare the fixed eight-level MLP on the frozen prompts](verifier/fixed-holdout.json)
- [Paired weight and scale reads, unroll factors and timing checks](verifier/mlp-reads.json)

## Can one draft cover more decisions?

- [Recycled pairs and the verified draft paths on both workloads](draft/paths.json)
- [DSpine projections, feature handoff, message updates and launch overlap](draft/projections.json)
- [Timing and agreement after changing how the draft launches its kernels](draft/kernels.json)
- [Uneven trees, history, adaptive costs and other proposal rules](draft/alternatives.json)
- [Training diagnostics and losses on verified prefixes](draft/fitting.json)
- [Candidate availability, ranking and basis fits](draft/shortlist.json)
- [Train on shifted starting points and replay the resulting trees](draft/restarts.json)
- [Multiple branch predictions using the same prefix](draft/forks.json)
- [Measure parent-specific corrections and their cost](draft/parents.json)
- [Refit the draft cache projection and quantization scales](draft/scales.json)
- [How often one more correct draft token actually removes a pass](draft/boundaries.json)
- [Predict the next tree shape using earlier verified decisions](draft/history.json)
- [Predict tree settings using 512 features](draft/hidden-small.json)
- [Predict tree settings using 4,096 features](draft/hidden-full.json)
- [Train to reduce future verifier calls](draft/costs.json)
- [Replace adaptive prices with fixed schedules](draft/fixed-prices.json)

## Where does prompt and cache time go?

- [Kernel schedules, prompt work and verified replay](context/reads.json)
- [Overlap Qwen scoring with draft KV construction](context/overlap.json)
- [Timing from the first prompt projection through the last](context/prompt.json)
- [Packed QKV products and prompt features](context/tiles.json)
- [Switch attention after short prompts grow into long replies](context/long-replies.json)
- [Earliest possible draft start and activation scale changes](context/early-start.json)
- [Short-prompt projection choices, timings and checks](context/short.json)
- [Change prompt length and output limits separately](context/length.json)
- [Cold retrieval checks on prompts with many order numbers](context/retrieval.json)
- [Long-prompt scaling and alternative KV readers](context/long-prefix.json)
- [Attention buffering, physical output projections and long FP8 products](context/pipelining.json)
- [Long requests, context boundaries and HTTP checks on both MLP settings](context/long-server.json)

## Can I reproduce it?

- [Verify weights while loading Qwen and check the greedy replies](runtime/parallel-start.json)
- [Load Qwen one layer at a time and compare every projection](runtime/streaming.json)
- [Graph capture, upload and first-request behavior](runtime/startup.json)
- [API replay and localhost checks](runtime/http.json)
- [Compare final library builds and exercise all three server configurations over TCP](runtime/release-binaries.json)
- [Fit all 38 controls in one process and verify isolated and shared replays](runtime/capture-pools.json)
- [Verify all 14 native libraries against a second clean compile](runtime/repeat-build.json)
- [Rebuild and refit the selected candidate from local pinned inputs](runtime/rebuild.json)
- [Rebuild the optional three-bit MLP and check API replay](runtime/rebuild-three.json)

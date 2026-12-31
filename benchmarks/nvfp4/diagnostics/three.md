# Three-bit storage for Qwen's MLP weights

The verifier spends most of its GPU time reading and applying Qwen's gate, up and down projections. This experiment asks how much of that time we can save if each of those weights occupies three bits. The tensor cores still multiply FP4 values. The input activations, attention, FP8 prefill, output head, proposal model and tree settings stay fixed.

There are two separate checks.

1. **Change the weights.** Refit the selected matrices using the same 60 calibration prompts and continuations as the four-bit engine. By default each weight uses one of eight levels between −2 and 1.5 in steps of 0.5, multiplied by its block scale. The other fits use either one or two tables of signed magnitudes. All three change the model. Measure throughput, task grades, agreement on fixed prefixes and exact replies separately.
2. **Change the storage.** Remove one bit per weight and restore the eight levels in the GPU registers. The [loader](three.py) checks every repacked weight. Before timing, it also compares a complete MLP in each of the 36 layers against the same refit stored as ordinary FP4. The packed inputs, SwiGLU result, residual and output must all match bit for bit.

## Run it

Follow the [build, calibration and DSpine fitting steps](../REPRODUCE.md) first. Keep the calibration trial at `$work/dev.json`. The refit writes a separate directory and leaves the original four-bit weights in place. Run each job on an idle card.

```bash
three=("$py" -m benchmarks.nvfp4.diagnostics.three "${paths[@]}")
"${three[@]}" --dev "$work/dev.json"
for suite in mix reserve; do
    file="$work/three-$suite.json"
    "${three[@]}" --suite "$suite" --out "$file"
    "${three[@]}" --replay "$file" --out "$work/three-$suite-check.json"
done
```

The benchmark rotates the run order for each prompt. It always includes `prompt_tiles4`, the four-bit control. Use `--plans kl12 all` to run only a subset alongside it. Replay scores the recorded sequences as linear causal chains, including the terminal decisions, and fails on a discrepancy. That checks the tree implementation against its own verifier. Compare with the original FP16 checkpoint separately for model quality.

## Can each group choose its own eight values?

The group scale is positive. Its unused sign bit can tell the loader which table to use for all 16 weights. Each weight still costs three bits, one for the sign and two for the magnitude index.

| Scale sign bit | Index 0 | Index 1 | Index 2 | Index 3 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 2 | 0.5 | 4 | 6 |
| 1 | 1.5 | 0.5 | 3 | 6 |

The [calibration kernel](../feedback.cu) tries 16 neighboring E4M3 scales with each table, including the error from earlier weights. It picks the lowest total squared error after applying the inverse activation factor. Ties favor the first table. The loader restores the FP4 magnitudes in registers, clears the selector from the scale and issues the same tensor core instructions. The selector requires keeping all eight scale bits. This rules out the six-bit scale layout used by some of the other matrices.

The [loader](three.py) stores eight consecutive pairs of weight tiles per thread block before moving to the next block. The down projection also stores the two columns' scales together. Each group of four lanes can fetch both sets in a single 16-byte read. The [kernel](three.cu) can begin reading the first weight tile before the gate finishes writing activations.

Rebuild `three.so` after changing the layout. The existing calibration files still work because the loader converts them in memory. The loader checks every layer against its four-bit representation before capturing the generation graph.

Use `--dual` for **all three commands**, including replay. The two-table fit lives in `$work/three-dual`. The original fit lives in `$work/three`.

```bash
"${three[@]}" --dual --dev "$work/dev.json"
for suite in mix reserve; do
    file="$work/dual-$suite.json"
    "${three[@]}" --dual --suite "$suite" --plans all kl36 --out "$file"
    "${three[@]}" --dual --replay "$file" --out "$work/dual-$suite-check.json"
done
```

For `all`, 5,435,817,984 weights take 2,038,431,744 bytes plus 339,738,624 scale bytes per pass. This is a payload calculation. It excludes activations, intermediate results, cache effects and the work of unpacking. In the actual calibration, 143,248,400 groups chose the second table.

## What if every group uses one table?

The `--fixed` fit gives every group the same four magnitudes (0.5, 2, 4 and 6), each with a sign. Each group still gets its own scale. We can skip the table selection for every weight and pair the scale reads for all three projections.

We kept the full eight bits of each scale. On the first 320 requests, keeping those bits for the down projection alone raised throughput from 1,623 to 1,742 tokens/s with the same 9,264 passes and replies. Rearranging the weights and pairing the full scale reads for all three projections reached 1,766 tokens/s. The winning layout reads more scale bytes and skips the six-bit unpacking instructions.

```bash
"${three[@]}" --fixed --dev "$work/dev.json"
"${three[@]}" --fixed --suite mix --plans all --out "$work/fixed-mix.json"
"${three[@]}" --fixed --replay "$work/fixed-mix.json" --out "$work/fixed-mix-check.json"
probe_file="$work/fixed-profile.json"
"$py" -m benchmarks.nvfp4.diagnostics.three_profile "${paths[@]}" \
    --fixed "$work/fixed-mix.json" --out "$probe_file"
```

The profile samples 64 passes per model across eight windows. On the initial requests the fixed table reduced GPU time per pass from **3.493 to 3.138 ms**. The gate, up and down projections fell from 1.865 to 1.513 ms. Together those three projections accounted for almost all the savings. The two models can generate different replies. Use the uninstrumented trial to compare complete requests.

To check the deployed backend, replay the same requests through a local HTTP connection. The client checks the reply IDs, stop and accepted path for each request. This run delivered 1,750 visible tokens/s including HTTP overhead, with the server already loaded.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.loopback "${paths[@]}" \
    --deployed --fixed --policy prompt_tiles4 --trial "$work/fixed-mix.json" \
    --out "$work/fixed-http.json"
```

## Does the speedup preserve answers?

In the initial 320 requests the two-table `all` plan ran at 1,708 visible tokens/s against 1,578 for the four-bit control. On the next 160 requests it ran at 1,615 against 1,495. That gain came with different answers. Across those 480 requests the three-bit model passed 404 tasks, the four-bit model passed 413 and the one-row FP16 reference passed 407. Only 20 three-bit responses matched FP16 exactly, including the stop token.

We rebuilt the fixed table and matched the original 72 calibration files byte for byte. The new kernels ran at 1,765 and 1,752 visible tokens/s on those two sets. All 88,667 decisions matched a causal replay using the same weights. The fixed table passed 414 of 480 tasks and matched FP16 exactly on 21 replies. A similar task score leaves plenty of room for different wording or reasoning.

Run just `all` alongside the four-bit control. Swap which one starts each prompt in a second launch. Use the [independent grading environment](../REPRODUCE.md#grade-separately) and the corresponding FP16 trial.

```bash
suite=mix
table=fixed  # or dual
fp16="$work/fp16-full.json"
for offset in 0 1; do
    file="$work/paired-$table-$suite-$offset.json"
    "${three[@]}" "--$table" --plans all --suite "$suite" --offset "$offset" --out "$file"
done
"${three[@]}" "--$table" --replay "$work/paired-$table-$suite-0.json" \
    --out "$work/paired-$table-$suite-check.json"
"$py" -m benchmarks.nvfp4.diagnostics.three_report --fork "$fork" --grader "$grade" \
    --reference "$fp16" --out "$work/paired-$table-$suite-report.json" \
    "$work/paired-$table-$suite-"{0,1}.json
```

For the separate held-out comparison, set `suite=fresh` and `fp16="$work/fp16-fresh.json"` before the loop. The [report](three_report.py) checks replies, stops, accepted lengths and prompt lookups before averaging times. It grades the additional math questions separately from throughput. The original four-bit decoder remains the primary candidate.

## Could we just pack the existing weights?

Run the [code histogram](entropy.py) on the CPU with the **original four-bit** calibration.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.entropy --work "$work" --out "$work/entropy.json"
```

We counted 5,308,416 tiles in the MLP projections. Every tile used more than eight distinct values, even after merging positive and negative zero. Letting each group of 16 weights pick its own eight values covers 16.05% of groups, before accounting for the table itself. Only 90 of 339,738,624 groups already fit the default fixed levels used by `three.cu`.

The measured entropy was 3.846 bits per MLP weight after merging zeros, or 3.845 bits when coding adjacent pairs. At the latter rate the weight stream would shrink by 105 MB per pass. This estimate assumes independent pairs, free tables, free decoding and no alignment overhead. More complex dependencies could yield a different rate.

Each matrix gets a separate histogram. Summaries weight each rate by the number of coefficients. The `all` summary includes attention and skips the precomputed first QKV. Neither summary counts scale bytes. The report keeps both zeros in `entropy_raw`. The `mag4` and `sy8` fields allow any four magnitudes or eight signed values per group. The `tile_` variants require one shared table per 1,024 weights. The `fits1467` field allows ±0.5, ±2, ±4 and ±6. The `fits123m4` field uses the restricted levels in this experiment. A seven-bit index into the 128 most frequent pairs misses the fraction shown in `pair_outside_128`.

## Which projections change?

Every gate/up pair has twice as many weights as a down projection. Count a pair as two units and a down projection as one. The 36 layers have a total budget of 108 units. The [plan definitions](three.py) use zero-based layer indices. Each trial records the full lists and actual MLP weight and scale bytes.

| Plan | Gate/up pairs | Down matrices | Units |
| --- | ---: | ---: | ---: |
| `prompt_tiles4` | 0 | 0 | 0 |
| `kl12` | 4 | 4 | 12 |
| `kl36` | 15 | 6 | 36 |
| `loss90` | 32 | 26 | 90 |
| `all` | 36 | 36 | 108 |

We ranked the 72 possible changes one at a time on 4,556 fixed next-token decisions from the remaining 20 development prompts. The KL plans favor the smallest increase in divergence from FP16 per unit. The loss plan weights that change by 0.25 and the change in the teacher logit gap by 0.75. The gap is the difference between the teacher's top logit and its logit for the token selected by the candidate. Measure the combined plan again because changes in different layers interact.

## How the load works

The E2M1 nibble has two zeros. The original narrow table uses the spare pattern for −2. The fixed and dual fits omit zero and store one sign bit and two magnitude bits. Each group of four words fits in three words by distributing the fourth word's bits into the unused bit of each nibble. A pair of 16 × 64 tiles takes 768 bytes for the weight codes, plus the group scales. Each warp lane issues a 16-byte read and an 8-byte read. The [CUDA loader](three.cu) reconstructs the original FP4 operands before the ordinary matrix multiply and reduction.

To isolate the storage effect on speed, keep the refit fixed. Comparing a three-bit plan with the four-bit control also changes the output lengths and the number of passes. Report milliseconds per pass and accepted tokens per pass alongside end-to-end tokens per second.

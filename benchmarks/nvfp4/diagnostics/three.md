# Three-bit storage for Qwen's MLP weights

The verifier spends most of its GPU time reading and applying Qwen's gate, up and down projections. This experiment asks how much of that time we can save if each of those weights occupies three bits. The tensor cores still multiply FP4 values. The input activations, attention, FP8 prefill, output head, proposal model and tree settings stay fixed.

There are two separate checks.

1. **Change the weights.** Refit the selected matrices using the same 60 calibration prompts and continuations as the four-bit engine. Restrict each weight to one of eight levels between −2 and 1.5 in steps of 0.5, multiplied by its block scale. This changes the model. Measure throughput, task grades, agreement on fixed prefixes and exact replies separately.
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

## Could we just pack the existing weights?

Run the [code histogram](entropy.py) on the CPU with the **original four-bit** calibration.

```bash
"$py" -m benchmarks.nvfp4.diagnostics.entropy --work "$work" --out "$work/entropy.json"
```

We counted 5,308,416 tiles in the MLP projections. Every tile used more than eight distinct values, even after merging positive and negative zero. Letting each group of 16 weights pick its own eight values covers 16.05% of groups, before accounting for the table itself. Only 90 of 339,738,624 groups already fit the fixed levels used by `three.cu`.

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

The E2M1 nibble has two zeros. The restricted levels need only one, so the compact representation uses the spare pattern for −2. Each group of four words fits in three words by distributing the fourth word's bits into the unused bit of each nibble. A pair of 16 × 64 tiles takes 768 bytes for the weight codes, plus the group scales. Each warp lane issues a 16-byte read and an 8-byte read. The [CUDA loader](three.cu) reconstructs the original FP4 operands before the ordinary matrix multiply and reduction.

To isolate the storage effect on speed, keep the refit fixed. Comparing a three-bit plan with the four-bit control also changes the output lengths and the number of passes. Report milliseconds per pass and accepted tokens per pass alongside end-to-end tokens per second.

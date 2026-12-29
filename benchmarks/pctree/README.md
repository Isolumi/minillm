# DSpark and PCTree on one RTX 5090

Can a better draft save Qwen3-8B verification passes without making each pass longer? We kept the [32-slot FP8 verifier](../forktree/engine.py) from the [DFlash experiment](../forktree/README.md) and replaced only the draft model and search. The [FP16 server](../../minillm/runner.py) is unchanged.

## Results

**25.4% more accepted drafts per pass, 19.8% more visible tokens/s.** On the same 320 requests, `compact` saved 2,072 passes (12,585 → 10,513) and cut 54 µs from the average pass. The control and `compact` each ran three times. Each intermediate variant ran once alongside them. [Measured results and paired intervals](results.json) include each launch.

| Variant | Accepted drafts/pass | Total decisions/pass | ms/pass | Visible tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Current DFlash (`hybrid`) | 3.453 | 4.453 | 7.568 | 569.4 |
| DSpark, one chain (`chain`) | 2.969 | 3.969 | 8.539 | 452.9 |
| DSpark, siblings share scores (`shared`) | 3.752 | 4.752 | 9.586 | 482.2 |
| PCTree, full vocabulary (`pctree`) | 4.081 | 5.081 | 9.354 | 527.1 |
| Parallel, four branches (`parallel`) | 4.046 | 5.046 | 7.507 | 647.7 |
| Tuned, full draft projection (`wide`) | 4.330 | 5.330 | 7.642 | 671.1 |
| Tuned, smaller draft projection (`compact`) | 4.330 | 5.330 | 7.514 | 681.9 |

Compared with the control, the 95% interval was **+23.2% to +27.6%** for acceptance, **52 to 57 µs saved** per pass and **+18.1% to +21.4%** for throughput. 301 requests took fewer passes, 9 tied and 10 took more.

- **Parent conditioning** raised acceptance 8.8% over the shared tree. Full-vocabulary PCTree still lost to DFlash on wall time.
- **Parallel scoring** brought pass time below DFlash with 0.9% fewer accepted drafts than full PCTree. Widening the search and softening the draft scores improved acceptance another 7.0%.
- **The smaller draft projection** saved 124 µs per pass versus `wide`. Their pass counts differed by one across 56,058 visible tokens. Of 55,717 tokens between the first and final decisions, 18 were outside the smaller vocabulary.

### Where the improvement came from

| Prompts | DFlash drafts/pass | Compact drafts/pass | DFlash tokens/s | Compact tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 128 instructions | 2.37 | 2.86 | 437.7 | 503.7 |
| 192 math | 6.06 | 8.48 | 871.4 | 1151.0 |
| 160 separate reserve prompts | 3.14 | 3.97 | 531.2 | 638.5 |

The gain came from longer matches. On the main mix, 90.3% of passes accepted at least one draft, close to the control’s 90.6%. The share accepting at least four rose from 32.8% to 43.2%. Excluding prompt copies, acceptance went from 3.433 to 4.310.

We also compared both proposals on the [same 12,536 DFlash prefixes](same-prefix.json), skipping 49 prompt copies. The [diagnostic](diagnostics/prefixes.py) saved both trees, committed only the DFlash tree, then compared the proposals with the verified reply offline. Compact matched farther on 5,500 passes, tied on 5,466 and matched fewer tokens on 1,570. Its draft graph averaged 1.280 ms versus 1.339 ms for DFlash.

### Output checks

**All 716 compact replies matched DFlash token for token, including stops.** Every intermediate policy also matched on the 320 main requests. Both finalists passed 233/256 main and extra math problems, 89/96 reserve math problems and 78/92 formatting checks. Both matched the separate FP16 runner on 130/716 complete replies. The FP16 runner scored 230/256, 90/96 and 77/92 on the same task checks.

## What changed

[DSpark Budget16](https://huggingface.co/ernie-research/DCore-DSpark-Qwen3-8B-Budget16) predicts 15 future positions in one five-layer forward pass. We use the fixed budget and leave its optional confidence head off. Its first row takes the last known token as input and predicts the next one. DFlash needs 16 input positions and discards its first row. Both use the same Qwen embeddings and vocabulary weights, FP8 draft projections, BF16 draft states and target features from layers 1, 9, 17, 25 and 33 (zero based).

The [full-vocabulary implementation](markov.py) follows [PCTree Algorithm 1](https://arxiv.org/html/2608.02123v1#S4). To score a possible child `c` at depth `d`, it adds a correction for the immediately preceding token `p`.

```text
score(c | p, d) = base[d, c] + dot(W1[p], W2[c])
```

The `chain` control follows one greedy continuation. The `shared` tree uses that chain’s next-token distribution for every sibling at the same depth. PCTree computes a separate distribution for each parent.

Normalize the scores separately for each parent. Add the log probability of each edge to its parent's path score. Each parent proposes four children. Keep all those children as candidates, but expand only the four most likely prefixes at the next depth. Finally take the 31 best prefixes across depths plus the root. Each selected prefix needs its ancestors, so ties favor shallower paths.

The serial version reads the second Markov matrix 15 times per draft. Three changes make it fit the pass budget.

1. **Pick likely tokens before computing corrections.** For `compact` and `parallel`, project the draft onto 98,304 rows with the largest W1 vector norms, forcing both stop IDs into that set. `wide` projects onto all 151,936 rows. Each depth shortlists 768 IDs by raw score plus the mean-centered bonus `0.25 × ‖W1[c]‖ + 0.35 × ‖W2[c]‖`. A large norm can signal a large learned correction. This bonus only selects candidates.
2. **Score adjacent rows together.** [One batched multiplication](parallel.py) computes the rank-256 corrections for every shortlisted parent and child across all depths. The first row uses the known root. The tree uses the unshifted base logits plus the actual correction and normalizes over the shortlist. This approximation can miss tokens the full model would have promoted.
3. **Spend the same 31 slots on better paths.** [One CUDA warp](frontier.cu) repeatedly takes the most likely remaining prefix. Adding a token cannot increase a path’s probability, so each parent comes before its children. The four-branch version enforces the same expansion rule as the paper. The tuned versions allow up to 31 branches and divide draft scores by 1.4 to give plausible alternatives more room. The target always selects greedily.

We chose the shortlist, projection and draft temperature on a separate 80-prompt development set. The compact projection depends only on DSpark's weights. Qwen can still return any excluded token.

### When the smaller projection costs matches

The main workload is mostly English. In a separate [32-request stress check](languages.json), all three variants returned identical replies and stops. On four requests for Mandarin in simplified characters, 106 of 504 interior tokens were outside the compact projection. DFlash took 250 passes, `wide` took 248 and `compact` took 263. For Spanish, both DSpark variants took 199 passes versus 185 for DFlash even though the smaller vocabulary covered every interior token. A wider projection can recover missing candidates, but the choice of drafter also matters. Four requests per language are too few to rank the engines by language.

## What stayed fixed

The same in-memory target handles every policy. It retains the calibrated FP8 linear layers, FP16 KV cache, ordered ancestor attention, full vocabulary projection and FP16 top-32 reranking. The [commit kernel](../forktree/search.cu) accepts matching edges and adds one target decision. The request-only prompt-copy shortcut and the 32 physical verification slots also stay fixed. The DSpark chain masks its 16 unused slots from commit.

- **Accepted drafts per pass** equals the total decisions after prefill divided by passes, minus one. The compulsory target decision includes a stop or the final token at the cap. Prompt copies count in the headline figure. [Results](results.json) also report acceptance excluding copies.
- **Pass time** is wall time after synchronized prefill divided by the number of passes. It includes drafting, tree construction, verification, commit and host work. **Tokens/s** counts visible IDs per second of wall time, including prefill, from formatted input IDs to completion. Model loading, graph capture, warmup and tokenization are outside the timer.
- We use **batch one** with thinking disabled and greedy decoding. The main mix uses 128 IFEval instructions and 192 GSM8K problems. The reserve uses 64 more instructions and 96 more problems. Both cap replies at 512 IDs. Another 80 short MT-Bench requests, 64 math problems and 92 formatting checks bring the comparison to 716 unique prompts.
- For **paired comparisons**, we interleave policies and rotate the first policy by request and launch. Differences use the control from the same launches. The paired 95% intervals resample entire requests within each group 10,000 times, keeping timing repeats together. [Control hashes](control.json) include every ID, stop, pass length and prompt-copy decision from the archived DFlash hybrid.

## Reproduce

Start from the [DFlash setup](../forktree/README.md#reproduce) with the pinned Qwen checkpoint, benchmark inputs, PyArrow and `forktree.so`. Run on an idle 5090. The additional download is revision-pinned and verified by SHA-256. The loader reads JSON and safetensors without executing model repository code.

```bash
fork=benchmarks/runs/forktree
work=benchmarks/runs/pctree
py=.venv/bin/python
"$py" -m benchmarks.pctree.prepare --work "$work"
bash benchmarks/pctree/build.sh "$work"
export MINILLM_FORK_WORK="$PWD/$fork" MINILLM_PCTREE_WORK="$PWD/$work"
"$py" -m pytest -q tests/test_forktree.py tests/test_pctree.py
run=("$py" -m benchmarks.pctree.benchmark --fork "$fork" --work "$work")
"${run[@]}" --suite full --offset 0 --policies hybrid compact --out "$work/pair-full.json"
"${run[@]}" --suite mix --offset 1 --policies hybrid chain shared pctree parallel wide compact \
    --out "$work/ablation.json"
"${run[@]}" --suite reserve --offset 1 --policies hybrid compact --out "$work/pair-reserve.json"
"${run[@]}" --suite mix --offset 1 --policies hybrid compact --out "$work/pair-repeat.json"
```

For a shorter comparison, run only `--suite mix --policies hybrid compact` with a fresh output path. To score a complete run, reuse the two separate FP16 reference files from the DFlash experiment, or create them with its [reproduction commands](../forktree/README.md#reproduce).

```bash
"$py" -m benchmarks.pctree.report --fork "$fork" --out "$work/results.json" \
    "$work/pair-full.json" "$work/ablation.json" "$work/pair-repeat.json" \
    "$work/pair-reserve.json" "$fork/reference.json" "$fork/reference-reserve.json"
"$py" -m benchmarks.pctree.diagnostics.prefixes --fork "$fork" --work "$work" \
    --trial "$work/pair-full.json" --out "$work/same-prefix.json"
```

An optional [vocabulary stress check](diagnostics/languages.py) asks for four short responses in each of eight languages. It compares pass counts and exact output IDs across the three variants. It does not grade language proficiency.

```bash
"$py" -m benchmarks.pctree.diagnostics.languages --fork "$fork" --work "$work" \
    --out "$work/languages.json"
```

### What would extra verifier slots buy?

The [replay](diagnostics/headroom.py) rebuilds the draft at every prefix of each archived reply. It checks that slots 0–31 match the live planner, then follows the new pass boundaries with a larger slot budget. Each draft sees only committed features up to that prefix. The replay keeps those features fixed, so it estimates the benefit of extra slots if they took no extra time.

On the 320 requests, [decisions per pass](headroom.json) rose from **5.33** at 32 slots to **5.75** at 64 and **6.44** at 256. Each count includes the compulsory target decision. Of the 9,504 ordinary misses, the wider tree recovered 5,241 at the original pass boundaries. Only 18 were outside the 98,304-token draft projection. This breakdown excludes copies, completed replies and passes that used all 15 proposals.

Rebuild the planner to include the diagnostic kernel, then supply the original FP8 trial.

```bash
bash benchmarks/pctree/build.sh "$work"
"$py" -m benchmarks.pctree.diagnostics.headroom "$work/pair-full.json" \
    --fork "$fork" --work "$work" --out "$work/headroom.json"
```

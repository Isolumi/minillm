# Where to resume on the RTX 5090

Start from the [frozen configurations](holdout.json). Use the 320 screening and 160 reserve requests for development. For another independent comparison, set aside new prompts before tuning. Time one greedy Qwen3-8B request at a time, from formatted IDs through the final pass. Check task scores and exact IDs including stops separately.

The [held-out replay](evidence/costs/phases.json) measured 2.87 ms of verification and 0.58 ms of proposal work in a 3.46 ms GPU pass. Verification still takes 83% of the time. The four-bit run cleared the throughput target on the timed mix, but [language-modeling loss](evidence/costs/precision.json) increased. I’d start with numerical accuracy.

## 1. Recover accuracy where three bits hurt most

The [projection timings](evidence/verifier/cost-three.json) explain why smaller verifier weights help. The fixed three-bit table saved 0.35 ms per pass compared with the four-bit MLP in that replay. Almost all the saving came from the gate, up and down projections.

On the [frozen comparison](../quality5090/README.md), the dual-table fit was 11.7% faster than four-bit and lost 4.03 percentage points of top-1 agreement with FP16 on WikiText. The fixed table gained 9.4% and lost 5.05 points. For each decoder, switching from its shortlisted choice to a complete head readout changed fewer than 0.25% of predictions. The MLP fits deserve a closer look before we spend time increasing the shortlist size.

We already tried [selecting whole matrices](evidence/verifier/sensitivity.json) for higher precision. Next, keep the three-bit weights and give a small number of **channels within a matrix** extra precision. Rank channels on calibration traces by how much restoring them reduces the difference from FP16 logits on the same prefixes. Include scale bytes, indices and the cost of applying the correction in the timing. Drop the idea if a full request loses the advantage over four bits or if the correction only helps the calibration set.

Start with [three-bit packing](diagnostics/three.py). [Causal replay](causal.py) checks that speculation preserves the chosen decoder’s decisions on the tested prompts. Matching FP16 is a separate question.

## 2. Fit the verifier on the inputs it actually sees

In the [seventh layer](evidence/verifier/ranges.json), the largest input magnitude to the down projection was 10,744 at the first prompt position. During decode, the largest observed value was 20.375. All 60 rows above the 28.16 quantization limit came from position zero. Prefill runs in FP8, so the four-bit decode path never processes that position. [Filtering those rows](evidence/verifier/forced-filter.json) alone did not give a reliable improvement.

A future [calibration](calibration.py) run could collect activations **during generation**, after the earlier layers have already been quantized. Fit on separate training prompts and keep both the layout and the verifier kernels fixed. Compare divergence from FP16 at identical prefixes, then rescore complete answers. This would test whether accumulated error matters more than the isolated outlier.

## 3. Teach the draft which misses cost another pass

The [fixed scoring rule](evidence/draft/fixed-prices.json) named `table111` saved 32 of 9,234 passes on the first screen and 12 of 5,881 on the reserve set. The reserve timing interval included no change. Testing that rule on all three server variants remains open.

The [earlier training run](evidence/draft/costs.json) estimated future calls without recovering branch hints at alternative prefixes. A next step is to replay **the first missed branch** twice on training prompts, once unchanged and once with that branch corrected. Continue both trees with their own recycled hints and actual pass lengths. Train the [proposal model](bridge/fit.py) to favor corrections that save a whole verifier call. Keep [future answers](evidence/draft/boundaries.json) confined to training. At inference time, use only information already in the [tree](spine.py). Keep the target, 32 slots and prompt handling fixed. Measure decisions per pass and milliseconds per pass together.

Other deferred work includes packing the draft MLP into three bits and fitting the proposal head at smaller ranks. Try those only if a profile still shows enough draft time to matter. Check every change against the same frozen weights, token limits and stopping rules as its control.

## 4. Check whether the power limit hides a kernel improvement

In the [screening replay](evidence/costs/phases.json), the RTX 5090 reported the software power cap active in 170 of 171 samples. Neither thermal slowdown flag was set in any sample. These readings describe one replay. They cannot tell us how much time the cap cost.

For the next kernel comparison, leave the card at its current 575 W limit. Alternate the two builds after warmup and record clocks, joules per visible token and wall time over complete requests. A reduction in verifier work could help the following layers sustain higher clocks even when the individual kernel timing looks unchanged. Use end-to-end throughput and task grades to decide whether to keep it.

## 5. Recover the first token without slowing short answers

The [output-limit check](evidence/context/length.json) used the original 320 requests against the frozen vLLM configuration. At limits of 1, 8, 32 and 128 tokens, MiniLLM reached 1.31×, 1.63×, 1.94× and 2.14× the vLLM throughput. It spent a median 7.37 ms on a one-token reply. More draft acceptance cannot shorten that request.

The [prompt check](evidence/costs/precision.json) also found one first-token difference against the full vocabulary path on the independent prompts. The earlier [fallback analysis](diagnostics/fallback.py) assumed a free, correct first token. Test whether a confidence check on the [shortlist](prefill.py) can recover the full-head decision with a selective fallback. Choose the threshold on calibration data and count both missed corrections and unnecessary fallbacks on separate data. Measure the cost of making the decision on the GPU, including any loss of graph capture. Keep the prefill and decode weights fixed. Agreement with the full output head is a narrower goal than agreement with the FP16 model.

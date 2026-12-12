# Cross-family replication for Journal of Intelligent Information Systems

Local commitment, 12 December 2026, Singapore. This supplements the primary
[PopQA design](../PLAN.md) without changing it. The Qwen development comparison
was known and Qwen generation had begun. No external outcome comparisons had
been inspected. The second model and design are fixed before its inference.
This is a local timestamped record, without public preregistration.

## Estimand

Does distinguishing two kinds of unchanged utility improve which questions
get retrieval when the generator changes? Replicate the method with its own
representations, generated response pairs, development proxy labels, fitted
parameters and calibration. There is no reuse of the Qwen weights, predictions
or routing masks. The secondary comparison is four minus three in percentage
points of PopQA normalized contiguous alias hits, at exactly 1,600 retrievals
on the same fixed 3,200 questions. The three states are harm, unchanged and
benefit. The four are 00, 01, 10 and 11 in direct then retrieved order, with
one indicating acceptance. Both scores are P(benefit) minus P(harm).

Keep every result, including null, negative and divergent effects. The two
generators share questions and a corpus. They do not constitute independent
test populations. Do not pool them or claim superiority across model families.
Hardware, model size, tokenizer, passage packing and precision differ.

## Fixed inputs and computation

1. Use HuggingFaceTB/SmolLM2-1.7B-Instruct, weights SHA-256
   f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8
   (HF revision 31b70e2e869a7173562077fd711b654946d38674). Check local
   ModelScope copy against file digests. Freeze all generator weights in
   native bfloat16. Use eval, SDPA, native chat template, left padding,
   greedy decoding to EOS or 96 tokens, seed 20261212, successive batches
   of 32 within each role and the final remainder. Keep all truncations.
2. Use the original development probe_train and calibration inventories in
   frozen order (1,200 and 500). Use the external input SHA-256
   9493740f35b7f64b2be49c3a6557a859f6761ff4877c9c4370393ebe1fd60657.
   Precompute BM25 top five locally with the primary read-only index and
   exact original question and passage formatting. Apply the identical
   1,440-token whole-passage prompt ceiling with this model's tokenizer.
   No reference, label or previous answer goes to the inference server.
3. Extract the 2,048-dimensional final hidden state at the last generated
   non-EOS token by an additional forward pass with explicit positions.
   Retain response text, token IDs, lengths, timings, selected passage IDs,
   and the inputs needed to reconstruct prompts. Do not replace incomplete
   or unfavorable examples. A missing direct feature blocks analysis.
   An empty retrieved response receives zero. Preserve interrupted attempts
   and resume only uncommitted batches after infrastructure interruption
   under the identical contract. Stop on semantic or integrity errors.
4. Score only the two development roles locally. Use the same frozen
   float32 DeBERTa proxy, CPU batches of eight, support and veto templates
   and proxy thresholds in the original study. Substitute only the answer
   in the appropriate slot of each template. A truncated NLI pair blocks
   fitting. Fit StandardScaler on train alone, then multinomial logistic
   regression separately on 3 and 4 states, using exactly the primary
   solver, regularization and calibration settings. Calibration uses only
   the 500 calibration rows. No tuning or exclusions using PopQA.

## Analysis and interpretation

Seal both full routing rankings before reading external aliases. Require
all 4,900 second-model pairs and the completed primary cohort before scoring
this replication. Use the primary normalization, tie hash, 10,000 paired
PCG64 bootstrap resamples (seed 20261212), reranking at the same quota.
Report the 2.5 and 97.5 percentiles and a fixed-mask sensitivity. An interval
spanning zero is unresolved. A positive lower endpoint supports a positive
secondary difference on this sample, subject to multiplicity. Also report
direct, always, expected uniform random and per-budget oracle, 25/50/75%
quotas, changed routes and outcomes, benefit and harm counts, and the two
alternative alias rules specified by the primary plan. All are descriptive
secondary analyses. Alias hits do not establish factual correctness and
development NLI labels do not validate free-form answers. There is no
claim about NLI revision. Keep the prior held-out material closed.

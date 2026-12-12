# A transfer test of paired retrieval decisions

Local analysis plan, 12 December 2026, Singapore. This file precedes all new
fits and benchmark inference. There is no public timestamp. The previous
development results, including the weak ranking of benefits, were known.
The PopQA header, source size, repeated questions and field completeness
were checked before design. An offline model-loading check produced no answers.

## What changes when the two zero-utility outcomes are split?

The primary comparison is the four-state probe minus the three-state probe
in percentage points of PopQA alias hits at exactly half the questions
retrieved by each. Both policies rank a batch. This isolates an operating
point, and does not measure an online saving. Use a two-sided paired
percentile interval at 95%. Only a lower endpoint above zero supports a
positive difference on this endpoint. A negative upper endpoint favors
three states. Otherwise treat the comparison as unresolved. An absolute
point is the target resolution, not a margin for an equivalence claim.
At 4% paired outcome discordance, a normal approximation with fixed decisions
and 80% power gives (1.96 + 0.84) sqrt(.04 / 3200) = .0099.
At 10% this is .0157. These are design scenarios, not observed rates or a
guarantee for reranked samples. The sample size is fixed at 3,200.

This is a new analysis of a fixed direct/RAG pair. The October confirmatory
test, scoring keys, FreshQA, Phi evaluation and validation material stay
closed. No verification effects, end-to-end competitor scores or human
correctness can be inferred. Nothing in the prior three development roles
or stored models is rewritten, retuned, or reassigned.

## Models and fixed decisions

* Verify the October fit protocol, all 2,200 paired records, direct records,
  and four-state artifact by SHA-256. Use its mean, scales, coefficients,
  temperature and threshold unchanged. The primary ranking is P01 minus P10.
* Fit separate controls on the same standardized 1,200 direct features.
  Three classes are harm, neutral, benefit. Two marginal logistic models
  predict direct and RAG acceptance. All use L2, C=.001, lbfgs, intercept,
  no weights, tol=1e-8, max_iter=1000, random_state=0. Match the four-state
  calibration procedure for the three-state model and each marginal, fitting
  one temperature per classifier on all 500 calibration examples alone
  (log T bounded by log .05 and log 20, scalar bounded, xatol=1e-12,
  maxiter=1000). Rank by benefit minus harm, marginal RAG minus direct
  probability, or one minus direct probability for the error ranking.
  Also use direct ridge regression of signed utility with intercept and
  alpha=1000 (inverse nominal C, no equivalence of loss scales assumed).
  Inspect uncalibrated four and three class rankings as sensitivity checks.
  No fit search, threshold re-selection, or abandonment based on results.
* On gate_dev describe the same rankings within each dataset at 25%, 50%
  and 75% and average rates with equal weight. Report separately the
  historical threshold, including its selection bias. All are descriptive.
* On PopQA add mean direct generated-token negative log likelihood
  (non-EOS tokens, higher first) and lower subject popularity first
  (privileged PopQA metadata only). Use increasing SHA-256 of the UTF-8
  string tie| followed by the row ID for ties. Secondary analyses report
  the same three budgets, the transported fixed threshold, direct, RAG,
  expected uniform random at matched k, and a budget oracle upper bound.
  Also show diagnostic rankings by P01 and negative P10, neither replaces
  the original score. The three-class control shares the feature vector.
  It is not a replication of Qian et al.'s feature set.
* For each ranking decompose gains over random into extra benefits captured
  and harms avoided relative to k/n times their respective totals. Give
  counts, disagreement of the two leading policies, paired changes and
  realized token usage. No cherry-picked subgroup or best-budget claim.
  Draw 10,000 query bootstrap samples with replacement, NumPy PCG64 seed
  20261212. Re-rank each sample at the fixed quota. Also show a fixed-mask
  sensitivity interval and descriptive reference hits by relation. No
  multiplicity-adjusted discovery claims for secondary analyses.

## External population, execution and measurement

Use [Mallen et al.](https://aclanthology.org/2023.acl-long.546/), official
[PopQA TSV](https://github.com/AlexTMallen/adaptive-retrieval/blob/8172ab04794a1651488207c230286b0b3786d736/data/popQA.tsv),
SHA-256 9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b.
Drop every repeated question within PopQA and any matching the 2,200
development questions after NFKC, case folding, replacing nonword characters
and underscores by spaces, and whitespace collapse. Drop empty normalized
questions and rows with blank subject names. For each subject ID choose the
row minimizing SHA-256 of row| plus original ID, then order subjects by
SHA-256 of subject| plus subject ID. Take the first 3,200 and retain that
order. Do not inspect old test sets for overlap. This procedure changes the
estimand to a subject-balanced, unique-question sample. Pretraining exposure,
shared entities across data sources and related questions remain possible.

Separate input and answer files. Generation sees only IDs and questions.
Use the local Qwen2.5-3B-Instruct snapshot aa8e72537993ba99e69dfaafa59ed015b17504d1,
NF4 double quantization fp16 compute, greedy, at most 96 new tokens, original
direct and RAG messages, read-only April 2026 Simple Wikipedia BM25 top 5
with the original whole-passage packing. Direct features come from a second
forward pass on the complete conversation through the final non-EOS token.
Compute token surprisal from this pass. Use left-padded batches of eight,
explicit positions for feature extraction and seed 20261212. Batching,
libraries and hardware may affect numerical outputs relative to October.
Record the environment and generation implementation before new inference.
Keep all IDs, raw prompts, token IDs, answers, timings, truncations, passage
identities and features. No revision or NLI scoring on PopQA. Fail closed
on inconsistent records. Preserve successful batches and interrupted attempts.
An infrastructure failure may resume the same uncommitted batch with the
same inputs and software, logged explicitly. No replacement of published
batches or reruns based on answers. A genuinely empty answer scores zero.
A missing direct feature or incomplete cohort blocks primary inference.
No look at aggregate results before all 3,200 pairs are complete. Store
decisions before joining to keys. Record observed batch times, without
translating these into a measured online speedup.

The primary outcome is an uninterrupted sequence of normalized word tokens
equal to a nonempty normalized possible_answers alias anywhere in the answer,
using the same normalization as for questions. Sensitivities use verbatim
case-sensitive substring matching and exact normalized whole-answer match.
Report all three regardless of direction. Alias hits can count hedges and
contradictions and miss valid paraphrases. No method can use keys to decide
retrieval. A separate human audit addresses development proxy quality.

# PopQA results

Each generator answered the same 3,200 questions twice. The two analyses
have separate fits and share the evaluation questions. We report them
separately. See [the data dictionary](DATA.md) for scoring rules.

## Allocation at a fixed quota

The entries count token hits. Uniform is the expected count for a random
allocation of the same number of searches. The last three columns count
questions with different decisions and how often only one policy scored
a hit on such a question.

| Generator | Searches | Uniform | Four | Three | Decisions differ | Four wins | Three wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 800 | 405.75 | 434 | 435 | 36 | 0 | 1 |
| Qwen | 1,600 | 439.50 | 472 | 472 | 12 | 1 | 1 |
| Qwen | 2,400 | 473.25 | 493 | 490 | 28 | 5 | 2 |
| SmolLM2 | 800 | 548.50 | 560 | 570 | 118 | 1 | 11 |
| SmolLM2 | 1,600 | 523.00 | 548 | 545 | 86 | 6 | 3 |
| SmolLM2 | 2,400 | 497.50 | 515 | 513 | 32 | 3 | 1 |

The primary estimate uses Qwen at 1,600 searches. Each interval below
measures four minus three in percentage points. We drew 10,000 paired
bootstrap samples with replacement, restarting PCG64 at 20261212 for
each generator. Reranking fills the quota anew in each draw. The
fixed analysis preserves the original action for every sampled copy.
These are percentile intervals conditional on each fitted policy.

| Generator | Rule | Direct | All retrieval | Four | Three | Reranked 95% | Fixed 95% |
|---|---|---:|---:|---:|---:|---|---|
| Qwen | Token | 372 | 507 | 472 | 472 | [−0.0625, 0.125] | [−0.09375, 0.09375] |
| Qwen | Verbatim | 384 | 531 | 496 | 496 | [−0.0625, 0.09453] | [−0.09375, 0.09375] |
| Qwen | Exact | 0 | 3 | 0 | 0 | [0, 0] | [0, 0] |
| SmolLM2 | Token | 574 | 472 | 548 | 545 | [−0.15625, 0.25] | [−0.09375, 0.28125] |
| SmolLM2 | Verbatim | 581 | 482 | 557 | 555 | [−0.1875, 0.25] | [−0.125, 0.25] |
| SmolLM2 | Exact | 3 | 77 | 31 | 29 | [0, 0.15625] | [0, 0.15625] |

Whole-answer matches are too rare in the Qwen outputs for the zero-width
interval to establish equivalence. None of the rules establishes factual
correctness. The other quotas and alternative rules are secondary.

## Why the four-class policy outscored uniform allocation

Qwen had 258 potential benefits and 123 potential harms under the token
rule. At half coverage, the four-class controller captured 120 benefits
and incurred 20 harms. A uniform allocation would yield 129 and 61.5 on
average. SmolLM2 had 168 potential benefits and 270 potential harms. Its
four-class controller captured 78 benefits and incurred 104 harms, against
expectations of 84 and 135. Both controllers lost fewer hits than expected
and also gained fewer. SmolLM2 scored highest among the listed practical
policies when keeping all direct answers.

These additional reranked intervals were computed after inspecting the
main results. They use the same sampling procedure, with no adjustment
for multiple comparisons. Entries are percentage points with 95% intervals.

| Four-class contrast at 1,600 searches | Qwen | SmolLM2 |
|---|---:|---:|
| Above uniform | 1.016 [0.453, 1.656] | 0.781 [0.109, 1.406] |
| From additional benefits | −0.281 [−0.734, 0.203] | −0.188 [−0.594, 0.188] |
| From avoiding harms | 1.297 [0.984, 1.672] | 0.969 [0.500, 1.469] |
| Relative to direct answers | 3.125 [2.469, 3.906] | −0.813 [−1.656, 0.031] |
| Relative to universal retrieval | −1.094 [−2.031, −0.094] | 2.375 [1.375, 3.344] |

## Qwen token hits by relation

We counted hits after allocating 1,600 searches across the entire cohort.
These descriptive counts use the original PopQA property identifiers.
See [cohort reconstruction](COHORT.md) for all three scoring rules.

| Property | Questions | Direct | All retrieval | Four | Three |
|---|---:|---:|---:|---:|---:|
| 22 | 150 | 14 | 21 | 12 | 12 |
| 91 | 371 | 43 | 33 | 37 | 37 |
| 97 | 49 | 10 | 20 | 14 | 14 |
| 106 | 80 | 13 | 8 | 14 | 14 |
| 164 | 297 | 2 | 12 | 10 | 10 |
| 182 | 236 | 64 | 80 | 75 | 75 |
| 218 | 165 | 1 | 8 | 4 | 4 |
| 257 | 151 | 12 | 28 | 23 | 23 |
| 292 | 42 | 4 | 7 | 4 | 4 |
| 422 | 166 | 107 | 125 | 130 | 131 |
| 472 | 11 | 5 | 5 | 4 | 4 |
| 484 | 379 | 33 | 33 | 42 | 42 |
| 526 | 395 | 8 | 24 | 12 | 12 |
| 533 | 342 | 4 | 19 | 15 | 15 |
| 560 | 145 | 45 | 67 | 58 | 58 |
| 639 | 221 | 7 | 17 | 18 | 17 |
| Total | 3,200 | 372 | 507 | 472 | 472 |

## Computation

The first two columns give generated tokens if every question took just
one path. The two half-coverage policies must first draft every answer.
Counts include the first end marker where present. They exclude prompt
tokens, search and the feature extraction pass.

| Generator | Direct alone | Retrieval alone | Four at 50% | Three at 50% |
|---|---:|---:|---:|---:|
| Qwen | 52,162 | 85,650 | 95,403 | 95,379 |
| SmolLM2 | 49,338 | 46,561 | 71,835 | 71,695 |

Every retrieval prompt included at least one passage. The 96-token limit
stopped 5 direct and 12 retrieval generations for Qwen and 2 direct and
22 retrieval generations for SmolLM2. All remained in the analysis.

The following measurements summarize local logs of completed paired
batches. Each batch ran both paths on all questions. Phase sums omit some
overhead. SmolLM2 used precomputed search results. The hardware, software
and batch sizes differ as described in [generation details](GENERATION.md).
These observations cannot estimate serving latency or the speedup from
deploying a policy. Batch logs are outside the numerical release.

| Measurement | Qwen | SmolLM2 |
|---|---:|---:|
| Batches × questions | 400 × 8 | 100 × 32 |
| Sum of batch wall times, s | 5,709.83 | 440.80 |
| Median batch time, s | 11.92 | 4.05 |
| First to third quartile, s | 10.00–14.92 | 3.60–5.49 |
| Direct generation, s | 1,394.63 | 56.84 |
| Direct features including surprisal where used, s | 100.33 | 9.65 |
| Search, s | 1,219.36 | Precomputed |
| Retrieval generation, s | 2,969.77 | 354.50 |
| Peak GPU memory allocated, GiB | 3.26 | 14.54 |

After an infrastructure interruption at 82 completed Qwen batches, the
run resumed with the first uncommitted batch under the same configuration.
Totals exclude downtime, initialization and restart costs.

## Reproduction

From the repository root, use new output names for each run.

~~~sh
python -B replay.py --output results.json
python -B transfer_diagnostics.py --output intervals.json
python -B supplement.py lengths --output lengths.json
~~~

The replay includes all ranking controls and measurements. The diagnostic
script reports additional contrasts at half coverage. The lengths command
uses the paired counts and the same ordering as the replay. The reported
batch timings and stopping conditions describe the original inference runs.

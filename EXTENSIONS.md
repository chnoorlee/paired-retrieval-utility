# When does splitting unchanged outcomes affect the decision?

[Follow-up design](plans/choice.md) · [Refitting](STABILITY.md) · [Retriever sensitivity](RETRIEVERS.md)

The questions and primary outcomes had already been examined before this work.
These checks are exploratory. The two PopQA evaluations share questions.
The archive has 3,000 questions, each with answers from three generators.
The unit of a reported count is one question for one generator.

## Replay

From the repository root, with the NumPy environment in the README, run

~~~sh
python -B caps.py
python -B assessments.py
python -B -m unittest test_choice
~~~

For simulation and choice, use the scientific Python environment in
[REFIT.md](REFIT.md). The simulation needs NumPy, SciPy, scikit-learn and
threadpoolctl. Choice additionally needs the pinned archives and encoder
described there. Use Python 3.11+ for the complete analysis.

~~~sh
python -B mechanism.py
python -B choice.py ./archives --snapshot ./minilm
~~~

Each script writes JSON to standard output. Compare with the corresponding
files in data. The cache option in choice.py accepts only arrays matching
the original local checksums. The snapshot route encodes texts from source.
Check numerical tolerances on other hardware. The analysis checks the
original calibrated half-coverage score columns at C = 0.001.

## Exact quotas, spending caps and price

[data/caps.json](data/caps.json) has 40 rows per study. A null price
means filling the quota. At a numerical price, select only scores strictly
above the price up to the quota, applied separately within each cell.
Price is measured in hits per search. Net hits subtract price times calls.
The uniform expectation matches the realized count within each cell.
Quartiles sum retrieval minus direct binary scores in descending score
order, within cells. No ranking is refitted here. Percentile ranges use
10,000 paired resamples of questions within datasets, with reranking.
Identical copies at the boundary fill only the remaining slots.
Each study resets NumPy PCG64 to seed 20261215 for this exploratory
analysis. The two PopQA runs use the same question order. The archive
shares a draw across generators for each task in CSV order.

| Study | Direct | Four exact | Four positive | Three exact | Three positive |
|---|---:|---:|---:|---:|---:|
| Qwen | 372 | 472 / 1600 | 472 / 1600 | 472 / 1600 | 472 / 1600 |
| SmolLM2 | 574 | 548 / 1600 | 548 / 1600 | 545 / 1600 | 545 / 1600 |
| Archive | 1996 | 2754 / 4500 | 2768 / 4354 | 2757 / 4500 | 2773 / 4351 |

Cells show hits / calls at a half cap. When the cap need not bind, the
schemes can use different numbers of searches. A price threshold of zero
failed to prevent losses relative to retaining all SmolLM2 drafts.
The skipped_at_half_zero list contains only cells where the policy
stopped early. In the archive these were GPT on Natural Questions
and TriviaQA. The four-class policy saved 81 calls on the first task
and 65 on the second. It avoided 25 harms and missed 11 benefits
in total. The three-class policy saved 83 and 66 calls, avoiding 26
harms and missing 10 benefits.

### Keeping the number of searches the same

After seeing these gains we asked how much they depend on *which* searches
the policy drops. This comparison conditions on each scheme's own half-quota
selection in each task and generator cell. If the original k searches gain
G matches over the drafts, a uniform subset of m of these searches gains
mG/k in expectation. We set m to the number retained by the zero-price
policy in that cell. This differs from the uniform baseline in the full
results table, which samples from all questions.

| GPT task | Scheme | Retained of 250 | Full gain G | Retained gain | Random subset expectation | Excess |
|---|---|---:|---:|---:|---:|---:|
| Natural Questions | Four | 169 | −4 | 5 | −2.704 | 7.704 |
| TriviaQA | Four | 185 | −15 | −10 | −11.100 | 1.100 |
| Natural Questions | Three | 167 | −4 | 5 | −2.672 | 7.672 |
| TriviaQA | Three | 184 | −17 | −10 | −12.512 | 2.512 |

All other original cells used the full half quota and contributed zero
to the excess. Across the archive, the four- and three-class rules gained
8.804 and 10.184 matches above the respective expectations. Both still
lost ten to the drafts on GPT TriviaQA. In every bootstrap draw we recompute
k, m and G within each cell after reranking, treating repeated questions
as separate positions. The 95% percentile intervals for the excess per
100 archive answers were [0.0018, 0.2132] and [0.0038, 0.2134]. These
intervals condition on the fitted scores and integrate out the random
subset draw. They do not measure the spread of a single random policy run.

## Label choice and regularization on archive data

In [data/choice.json](data/choice.json), arrays list three then four.
Each record is one task and generator. Fixed counts use 250 searches
per 500 evaluation questions. Rows marked split use 50 calibration
questions per task to fit one temperature per generator and scheme
pooled across tasks. The other 50 per task supply validation gains over
the direct path at 0, 5, 10, 15, 20 and 25 searches. Ties favor three
classes for scheme choice at 25 searches, and fewer calls for utilization
choice within a scheme. Each selected fraction is then applied to the
corresponding evaluation cell. These are separate procedures.

There were 13 ties in 18 scheme comparisons. The chosen schemes yielded
2,751 matches against 2,755 for always using three classes and 2,756
for always using four under the same recalibration. Independently choosing
utilization produced 2,690 at 3,150 searches and 2,736 at 3,250.
The remaining rows use all 600 calibration questions per generator.
They report four prespecified penalty settings for sensitivity, without
choosing the best one on the evaluation data.

## Simulated pairs

[data/mechanism.json](data/mechanism.json) summarizes 200 paired fits
per cell. See the follow-up plan for logits and inputs. Unit-temperature
fits share samples between schemes and penalties. Both act on the same
independent 10,000-point test draw in every cell. The oracle selects
the largest 5,000 true gains. All values with suffix _pp are expected
gains or differences per 100 test points. Regret subtracts a policy's
average gain from the oracle gain. A positive mean difference favors
four. Increasing a changes neutral curvature and the outcome mix.
This intentionally favorable synthetic model cannot estimate the
prevalence of such structure on real questions.

## Masked reference checks

[data/assessments.csv](data/assessments.csv) contains the study dataset,
generator, question digest, an exact within-pair text equality flag and
two sets of binary or uncertain labels for the direct and retrieval
answers. There are 480 pairs with different original actions at half
coverage. We checked the original scores against the source answers
before masking. The review inputs contained the question, references,
item number and answers A and B. They omitted the branch, controller,
generator, original scores and keys mapping responses to actions.
Python random seed 560031 determined answer positions and shuffled
pairs. The two PopQA generators were mixed. Seed 20261216 reshuffled
each block and all A and B positions were reversed for the second pass.
We checked the reversal and identifiers before mapping back to paths.

Two separate OpenAI Codex (GPT-6) contexts judged each answer against
only the supplied references and question. Accept an answer that states
the reference in the requested role, including equivalent wording.
Reject a wrong answer, a name in an unrelated role, a refusal or an
omission. Record ? when equivalence is ambiguous or only partial.
Both responses may pass or both may fail. These are automated assessments
with shared model and references, without independent fact checking or
human ratings. Generating new assessments can give different labels.
The public files allow recomputing contrasts conditional on these labels.

In [data/assessments.json](data/assessments.json), identical categories
include two question marks. Agreed binary excludes them. Changed binary
counts agreements that differ from original scores. Complete pairs have
two agreed binary scores. Partial pairs stay in both envelope calculations.
Fix agreed binary responses, allow every remaining one to take either
value and subtract three-class hits from four-class hits. The equal-text
envelope additionally forces identical answers within each pair to cancel.
This reduces the archive range from [−21, 11] to [−17, 7]. No envelope
estimates absolute correctness or sampling uncertainty.

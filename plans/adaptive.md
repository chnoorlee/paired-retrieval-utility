# Independent analysis of public paired predictions

12 December 2026, Singapore time. Local plan written before fitting or
inspecting outcome values or scores. The archive structure, development JSON
value types, question counts, ID uniqueness and question duplication were
checked. The motivating Qwen development results were known. PopQA generation
is underway. Its results have not been inspected. This supplementary study
cannot replace or change the planned primary analysis in ../PLAN.md.

## Sources, units and roles

Use only the public Adaptive-RAG release at
https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb
with source/predictions.tar.gz (SHA-256
56f49ead6689ae85020662592bb1ee24aaf73573fa4cb51a8fec56d2b1d987f8)
and source/processed_data.tar.gz (SHA-256
6482d1c567f7a9f169e96f01c1c5c85328026c8c8c88f2116f48482c2a1c7db9).
This public archive's test_subsampled is a held-out benchmark subsample
for our analysis. It is separate from every closed October partition,
which remains off limits. Do not use silver labels, correctness-filtered
subsets, original fitted routers or the iterative strategy. No new generation.
The archive pairs include any effects of changes in prompts and decoding.

Match every record by dataset and question_id in nq, squad, trivia,
2wikimultihopqa, hotpotqa and musique. Use prompt set 1 and the released
nor_qa and oner_qa pairs for flan_t5_xl, flan_t5_xxl and gpt. Verify all
500 IDs per cell and agreement of reference sets across branches and
models. Stop for an alignment problem. Preserve every held-out question,
including empty predictions and both-miss pairs. The 3,000 evaluation
question strings are unique under ../common.norm. No question in the
3,000 development records matches evaluation. Remove BOTH members of the
one duplicated development question, then reserve the first 100 in each
dataset for temperature calibration after sorting ascending by SHA-256 of
the UTF-8 string cal|dataset|question_id. Pool the remaining 2,398 for
training per model. Report intersections of the archive questions with
Qwen development and sampled PopQA inputs. Do not merge the studies.
No claims of absence from pretraining, prompt examples or encoder training.

## Measurement and features

For each response compare to any of the corresponding archive ground_truth
strings. Lowercase, delete ASCII punctuation, replace standalone articles
a, an, the by spaces, and collapse whitespace. A hit requires equality of
the whole normalized strings and a nonempty normalized reference. Empty
normalized predictions score zero. This harmonized exact-match rule is the
training target and main archive endpoint. As a sensitivity analysis score
the SAME predictions and policy choices for a contiguous nonempty reference
token sequence using ../common.norm. Do not choose metrics by outcome.

Use a fixed, public sentence-transformers/all-MiniLM-L6-v2 encoder,
snapshot 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, model.safetensors
53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db.
Encode question and direct prediction separately on CPU, eval mode,
float32, truncate at 256 tokens with special tokens, attention-mask
mean pooling of the last layer, L2-normalize each and concatenate (768).
Fit feature-wise StandardScaler on the training partition only.
No retrieval, reference, silver label, dataset indicator, model internals
or model name in the features. The archived direct prediction is the
available system output and may already have been postprocessed.

## Comparison

Refit each controller separately per generator, sharing its input data,
features, splits and scaling. Apply ../PLAN.md's logistic hyperparameters,
temperature scaling and ridge regression unchanged, including to a fresh
four-class model ordered as 00, 01, 10, 11. Audit convergence and the
temperature search. Retain and report any boundary fits. Primary archive
contrast is calibrated four minus calibrated three classes (harm, neutral,
benefit). Compare the two marginal models, direct error, ridge, uncalibrated
four and three, benefit-only, harm-avoidance-only and a longer-direct-answer
first baseline (number of whitespace-separated words). Also fit a three-class
question-only model on the first 384 columns as an input ablation.

For a structural diagnostic, replace only the calibrated four-state neutral
log-sum-exp by its tangent at the standardized training mean zero, retaining
the two signed logits without refitting. Compare its signs, absolute scores,
decision changes and selected outcomes with the intact four-class fit.
Also apply this diagnostic to Qwen development and PopQA, after the
original analysis is sealed for each. Its development interpretation is
post hoc. It does not affect the original PopQA endpoint or ranking.

Freeze all archive scores, orders and ID manifests using only question
and direct prediction on held-out inputs before joining held-out targets.
Use 25%, 50% (focal) and 75% routing within each generator and dataset.
Break ties as in ../PLAN.md with ID dataset|question_id. Include direct,
all single-step, expected uniform and oracle at each budget. Report gains
over random as extra benefits and harms avoided. Report action and scored
disagreements, results per setting and means with equal weight over the
six datasets and three generators. The archive has 3,000 evaluation
questions and 9,000 paired records. The latter are not independent.

At 50% use paired percentile intervals (2.5%, 97.5%) on the four-minus-three
difference in percentage points, with 10,000 stratified bootstrap replicates.
Resample 500 question IDs with replacement within each dataset, PCG64 seed
20261213 in the dataset order above. Share draws across generators, metrics
and policies, reranking to exactly 250 selections in each resampled cell.
Also report fixed-mask sensitivity. Estimate uncertainty over evaluation
questions conditional on the six tasks, fitted models and published answers.
No repeated-training inference, equivalence test, cross-generator population
claim or selection of a winning cell. All supplementary results are descriptive.
No use of these answers to tune the Qwen study or to claim a reproduction
of another research group's full system.

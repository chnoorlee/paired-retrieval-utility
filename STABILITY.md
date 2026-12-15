# How much does the controller change when development questions change?

This [exploratory analysis](plans/stability.md) repeats the fits on the same
stored answer pairs and features. It measures sensitivity to the questions
available for training and calibration. It does not repeat generation, rebuild
the retrieval index or vary the feature representation.

## Results at half budget

All 400 paired draws completed, giving 4,000 calibrated fits with
temperatures between 0.834 and 2.446. The table shows four-minus-three
hit-rate differences in percentage points. Brackets give the central 95%
of the draws. Counts are positive, tied and negative draws, respectively.

| Study | Fixed mean [range] | Counts | Joint mean [range] | Counts |
|---|---:|---:|---:|---:|
| PopQA, Qwen | +0.005 [−0.094, +0.125] | 167 / 89 / 144 | +0.003 [−0.157, +0.156] | 143 / 109 / 148 |
| PopQA, SmolLM2 | −0.086 [−0.313, +0.095] | 68 / 38 / 294 | −0.084 [−0.375, +0.156] | 89 / 31 / 280 |
| Archive, pooled | +0.047 [−0.134, +0.211] | 285 / 9 / 106 | +0.051 [−0.200, +0.278] | 257 / 13 / 130 |

Every study had both positive and negative draws. On fixed evaluation questions, changing
the development draw changed a larger share of decisions on average than
changing the coding on the same draw. The following percentages count
all positions where the chosen path differed.

| Study | Change coding | Change draw, four | Change draw, three |
|---|---:|---:|---:|
| PopQA, Qwen | 0.705 | 17.153 | 17.039 |
| PopQA, SmolLM2 | 2.456 | 28.684 | 28.244 |
| Archive, pooled | 3.828 | 28.178 | 28.296 |

## Replay the numerical evidence

Run the following from the repository root with NumPy 2.4.4. Use fresh
output paths. The numerical replay needs no model packages. The unit test
that fits a synthetic example also needs the refit dependencies.

~~~text
python -B refit_stability.py --output replay-stability.json
python -B -m unittest test_refit_stability
~~~

Compare the output with [data/stability.json](data/stability.json). The script
reads [data/stability.npz](data/stability.npz) and the existing study CSVs,
checks IDs, mask dimensions and every allocation quota, regenerates evaluation
draws and counts hits directly from the two observed binary outcomes.

Each generator array has axes for replicate, evaluation (fixed, resampled),
controller (four, three) and packed positions. Use
`np.unpackbits(array, axis=-1)` with default bit order. A one chooses the retrieval
pipeline. Fixed positions follow CSV order filtered by generator. Resampled
positions follow the corresponding evaluation draw. The temperature array
has axes for replicate, generator and controller. The generator order is
`qwen2.5-3b`, `smollm2-1.7b`, `flan_t5_xl`, `flan_t5_xxl`, `gpt`.

## What varies in each replicate

We drew questions with replacement independently by split and within source
dataset, keeping each stratum size. Controllers and generators sharing the
same questions used the same indices. NumPy's
`default_rng([20261215, cohort, replicate, stage])` used cohort 0 for PopQA
and 1 for the archive, replicate indices 0 through 399, and stages 0, 1 and
2 for training, calibration and evaluation. For training and calibration,
visit strata in sorted order of the dataset labels. For evaluation, visit
contiguous cells in CSV order after filtering by generator. This gives
one cell for PopQA and six 500-row cells for the archive, in order
`nq`, `squad`, `trivia`, `2wikimultihopqa`, `hotpotqa`, `musique`.
For each cell, sample as many positions as its size with replacement,
then put the indices back in that cell's positions in draw order. The
released joint masks refer to the resulting positions. Sorting archive
evaluation cells alphabetically would misalign masks and outcomes.

* Each PopQA generator used 200 TruthfulQA and 1,000 HaluEval training
  questions, with 100 and 400 calibration questions, respectively. We
  evaluated token hits separately for each generator, selecting 1,600 of
  3,200 PopQA questions.
* Each archive generator used 2,398 training questions (398 from TriviaQA,
  400 from each other dataset) and 100 calibration questions per dataset.
  We selected 250 of 500 questions in each dataset and generator cell and
  pooled exact matches across 18 equal cells. The three generators share
  the same 3,000 evaluation questions.

For every draw and generator we refitted training-only standardization and
two multinomial logistic regressions with C = 0.001, L-BFGS, tolerance
1e-8 and at most 1,000 iterations. Repeated training observations enter the
scaler and objective with their multiplicities. For binary direct and
retrieval labels B and R, the classes are 2B + R and 1 + R − B, respectively.
Each model minimized calibration negative log likelihood over a scalar
temperature from 0.05 to 20 using the calibration draw. We ranked questions
by the probability of benefit minus the probability of harm. Each fit
ranked both the original evaluation set and the paired resample, breaking
ties by the original digest and then by draw order among identical copies.

The fixed evaluation changes training and calibration only. The joint
evaluation additionally resamples the evaluation questions. Differences
are four minus three in percentage points. The reported ranges are the
empirical 2.5th and 97.5th percentiles with linear interpolation. They
describe the perturbations studied here and provide no equivalence test.
On the fixed questions, we compare switching controllers within a draw
with switching draws for one controller. The first comparison averages
400 differences in allocation. The second averages 200 differences over
disjoint pairs (0 with 1, 2 with 3, and so on). Each rate divides the
number of positions changing path by all positions. These rates describe
distinct perturbations and do not decompose variance.

## Repeat the fits

Use the versions and upstream sources in [REFIT.md](REFIT.md). With a new
cache directory and the two input directories specified there, the following
offline command reconstructs the archive subset. It writes features and
development labels locally. Keep these files separate from the public masks.

~~~text
python -B refit_stability.py --archive-only --source ./archives --snapshot ./minilm --fit ./new-cache --reps 400 --jobs 2 --save archive-masks.npz --output archive-results.json
~~~

PopQA refits also require the original direct-answer hidden states and
development labels. The release omits those inputs. See [GENERATION.md](GENERATION.md)
and the [primary](plans/popqa.md) and [replication](plans/replication.md)
plans for their construction. The public masks allow independent recomputation
of allocation effects for both generators, conditional on those fits.

To run all five generators with locally prepared inputs, omit `--archive-only`,
`--source` and `--snapshot` and point `--fit` to a directory with files for
each generator and no prior draws. Each `<generator>.npy` contains float64
features in training, calibration and evaluation order (4,900 by 2,048
for PopQA or 5,998 by 768 for the archive). Each `<generator>.npz` holds
the binary two-column matrix `y` for training and calibration (direct,
retrieval), dataset vectors `tr` and `cal` for those splits, and evaluation
digests `ids` in published order. Generator rows within each cohort must
refer to the same questions in the same order. The original-data check
requires a maximum absolute score discrepancy below 1e-5 and identical
half-budget selections. Numerical libraries can affect near ties.

After an interruption with 31 complete draws, we retained them and resumed
at index 31. Repeating draws 0 and 30 gave identical allocations and
temperatures within 1e-6 absolute and 1e-7 relative tolerance. The full-data
check across five generators before resumption found a maximum absolute
score discrepancy of 1.06e-8 and no change to any half-budget allocation.
We also exercised the archive reconstruction above with two replicates
from the upstream files. For all three archive generators, the rebuilt
features, labels, strata and evaluation IDs matched the inputs to the main
run. Both replicates reproduced the released masks and temperatures exactly.

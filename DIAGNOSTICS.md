# Exploratory diagnostics for the archive study

These **post hoc** comparisons examine how a policy's advantage over
uniform retrieval divides between capturing more benefits and avoiding more
harms. They also compare the controllers with simpler alternatives. The
[archive plan](plans/adaptive.md) specified the decomposition and the
four-minus-three interval. The additional intervals were chosen after
examining the results. All estimates in the JSON use normalized exact match at
50% retrieval on the published Adaptive-RAG answer pairs.

## Reproduce

Run from the repository root with Python 3.10 or later and NumPy 1.22 or
later. The local verification used Python 3.14.3 and NumPy 2.4.4.
The output must be a new JSON file.

~~~text
python -B -m unittest test_diagnostics
python -B diagnostics.py --output archive_diagnostics.json
python -B figures.py archive_diagnostics.json --out plots
~~~

The last command requires Matplotlib (tested with 3.10.8). It creates
two vector PDFs. The components plot uses the observed 50% quota and its
exploratory intervals. The budgets plot extends the point estimates to
every integer quota from 0 to 500 per cell after seeing the archive
results. It has no simultaneous uncertainty bands. The dotted reference
lines mark the three originally planned budgets. The curves average
equally across the 18 cells and cannot be used to select a validated
optimal budget on this sample.

The script reads only [data/adaptive.csv](data/adaptive.csv) using the
[public replay](replay.py). Synthetic tests check repeated draws straddling
the cutoff, varying event prevalence and shared draws across models against
an implementation that expands every sampled copy.

## Interpreting the output

Each policy selects 250 of the 500 questions in each of 18 dataset and
generator combinations. A benefit is a direct miss changed to a hit.
A harm is a direct hit changed to a miss. The two unchanged states contribute
zero to every paired difference. The field opportunities gives the total
and four-class selected counts of benefits and harms.

For a cell of size n, let G and H be the counts of benefits and harms and
g and h the counts selected by the four-class model. A uniformly chosen
set of n/2 questions includes each question with probability 1/2. The
expected counts in that set are G/2 and H/2. No extra random policy
draws are needed. The entries in contrasts use percentage points.

| JSON key | Quantity |
|---|---|
| extra_benefits_pp | 100 × (g − G/2) / n |
| avoided_harms_pp | 100 × (H/2 − h) / n |
| versus_random_pp | Four classes minus expected uniform retrieval, equal to the sum of the two components |
| versus_three_pp | Four classes minus three classes with the same features |
| versus_error_pp | Four classes minus ranking by estimated direct error |
| versus_marginals_pp | Four classes minus the difference of two marginal hit probabilities |
| versus_question_only_pp | Four classes minus a three-class model using only the question |
| versus_tangent_pp | Four classes minus the fitted four-class model with a linearized neutral logit |
| three_versus_question_only_pp | Three classes with both question and answer features minus three classes with question features alone |
| three_versus_marginals_pp | Three classes minus the difference of two marginal hit probabilities |

The three-class input comparison isolates inclusion of the direct prediction
embedding for this training procedure. The four-class comparison against
question-only also changes the training labels. The two decomposition
terms depend on how many opportunities exist and how the policy ranks them.
For instance, when G is positive, the extra-benefit term equals
100 × (G/n) × (g/G − 1/2). A larger term on one generator does not by
itself show better ranking of beneficial questions.

## Uncertainty

The field delta_pp uses the observed sample. The field interval gives the
2.5th and 97.5th percentiles of 10,000 paired bootstrap draws with linear
quantile interpolation. Within each dataset, the script samples 500
questions with replacement, using PCG64 seed 20261213 in the same dataset
and row order as replay.py. All three generators and all policies share
that draw. Each ranking is applied to the resampled copies with the same
tie rule and an exact quota of 250. Counts G and H are recomputed per
replicate. The uniform expectation therefore tracks the prevalence of
benefits and harms in each draw.

The script verifies the four-minus-three differences against replay.py in
all 180,000 cell replicates. Counts are combined before converting to
percentage points and computing percentiles. With equally sized cells,
this gives equal weight to each dataset per generator in models, and each
dataset and generator combination in macro. There are 3,000 distinct
evaluation questions and 9,000 paired records. The two component interval
endpoints need not add to the endpoints of the overall interval.

These are pointwise, descriptive intervals without a multiplicity
adjustment. No model is refitted. Uncertainty is conditional on the
fitted scores, fixed tasks, archived answers and exact-match rule.
The analysis does not establish equivalence, human correctness, causal
effects of retrieval alone or generalization across generator populations.

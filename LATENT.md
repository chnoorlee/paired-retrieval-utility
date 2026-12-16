# Can the model learn two neutral logits from a single unchanged label?

This [exploratory comparison](plans/latent.md) uses the original training
samples and held outcomes of the five generators. It tests whether a model
with four affine logits can exploit the extra parameters when the training
labels describe only the change in score. All policies here use temperature
one. The main experiments estimated temperatures on a calibration sample.

## Results

Each policy retrieves for 1,600 of 3,200 PopQA questions per generator
and 250 of 500 questions per archive dataset and generator. The first
four result columns count PopQA token hits or archive exact matches.
Switches count questions where Four and Latent chose different paths.
A win means Four scored one and Latent zero. A loss reverses the scores.

| Study | Three | Tied | Latent | Four | Switches | Wins | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| PopQA, Qwen | 472 | 473 | 472 | 471 | 10 | 0 | 1 |
| PopQA, SmolLM2 | 545 | 543 | 545 | 543 | 116 | 5 | 7 |
| Archive, FLAN-T5 XL | 798 | 793 | 798 | 794 | 154 | 14 | 18 |
| Archive, FLAN-T5 XXL | 901 | 900 | 901 | 905 | 170 | 29 | 25 |
| Archive, GPT | 1060 | 1060 | 1060 | 1061 | 72 | 6 | 5 |
| Archive, pooled | 2759 | 2753 | 2759 | 2760 | 396 | 49 | 48 |

Every asymmetric initialization gave exactly the actions of Three on
the held questions. Every symmetric initialization gave those of Tied.
The archive pool combines the same six datasets for three generators
that share questions. The net gain of one match hides 97 changes in
correctness and another 299 decisions that preserved the score.

## Which labels enter the loss?

Let B and R denote binary scores for a draft and its retrieved answer.
For all four policies we standardize features on training rows alone,
add the sum of squared slope norms divided by 2C to the summed negative
log likelihood, set C = 0.001 and leave intercepts unpenalized. Every
policy ranks by estimated benefit probability minus harm probability
and uses the same digest order for ties.

* Three uses one logit for each value of R − B.
* Four fits the observed joint classes 00, 01, 10 and 11.
* [Tied](TIED.md) assigns each unchanged pair weight 1/2 on each neutral
  class. Its loss on that pair is −(log p₀₀ + log p₁₁)/2.
* Latent uses four logits with the same slope penalty as Four.
  It observes only R − B. Its loss is −log(p₀₀ + p₁₁) on unchanged
  pairs, −log p₀₁ on gains and −log p₁₀ on losses. The two neutral
  components are interchangeable. Their indices carry no information
  about which pairs succeeded.

The grouped likelihood is nonconvex. We used L-BFGS-B without bounds
on the mean penalized objective, starting from Tied and from six
perturbations specified in the [plan](plans/latent.md). The symmetric
start gives both neutral logits the same initial coefficients. The
other starts add opposite slope vectors of norm 0.05 or 0.5 and opposite
intercept shifts of 0.5. We selected by training objective alone, breaking
ties within 10⁻¹² in start order. No calibration rows enter this experiment.

All 35 runs met the optimizer's stopping criteria. The largest absolute
gradient component at termination was below 1.56 × 10⁻⁷. For each
generator the first asymmetric start won under the tolerance rule.

| Generator | Symmetric objective | Selected objective |
|---|---:|---:|
| Qwen | 0.752390 | 0.731735 |
| SmolLM2 | 0.537748 | 0.519586 |
| FLAN-T5 XL | 0.577689 | 0.567434 |
| FLAN-T5 XXL | 0.614150 | 0.604212 |
| GPT | 0.535816 | 0.526775 |

Across the 30 asymmetric runs the absolute gaps between neutral
intercepts ranged from 24.985 to 29.032. In each run we tracked the
component with the lower fitted intercept across all training and
evaluation rows. Its maximum share of the combined neutral probability
was below 7.838 × 10⁻¹¹ across those runs. This near disappearance
explains why the extra capacity went unused here. Unpenalized intercepts
let a component's mass approach zero. Optimizer termination does not
prove a finite global optimum. Other initializations, penalties or data
may give different results. Agreement at this quota establishes neither
equal scores nor equal decisions at other quotas.

## Replay and refit

From the repository root, NumPy suffices for these commands.

~~~text
python -B latent.py --details
python -B -m unittest test_latent.LatentReplayTest
~~~

[latent.py](latent.py) reads [data/latent.npz](data/latent.npz) and the
published study CSVs. For each generator the array contains packed
decision bits in CSV order filtered by generator. Unpack with
`np.unpackbits(array, axis=1)`. One means retrieval. The ten rows
are Three, Four, Tied, then Latent from the symmetric start and from
seeds 0 through 5. The `_ids` digest checks row order. Each `_stats`
row gives success, iterations, penalized mean objective, gradient
infinity norm, neutral slope difference norm and absolute neutral
intercept gap. The `_share` array gives the maximum within-neutral
share described above per start. The replay checks all quotas and
recomputes hits from both outcomes. It also checks Three and Four
against the published unit-temperature score columns where available
(Qwen and the archive). Optimizer diagnostics are stored summaries.
Recomputing them requires a refit.

Use the input layout in [STABILITY.md](STABILITY.md) and package
versions in [REFIT.md](REFIT.md). For the archive alone, build a new
local input directory from the two published archives and the pinned
encoder, or reuse the same cached features as in the stability study.
Use fresh output paths.

~~~text
python -B -c "from pathlib import Path; from refit_stability import archive_inputs; d=Path('archive-cache'); d.mkdir(); archive_inputs(Path('archives'), Path('minilm'), d)"
python -B latent.py --archive-only --refit archive-cache --output archive-latent.npz --details
python -B -m unittest test_latent
~~~

For all generators, supply a directory with both cohorts' features and
development labels. The public release excludes the PopQA hidden states
and development labels. [GENERATION.md](GENERATION.md) describes the
source runs. Each refit checks the grouped gradient by central differences
on a synthetic example before training.

~~~text
python -B latent.py --refit all-cache --output all-latent.npz --details
~~~

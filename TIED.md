# Tying the two neutral logits

This is an [exploratory archive comparison](plans/tied.md), defined after
the main archive results and before this additional fit. All three
policies use unit temperature. Run from the repository root with the
[offline refit environment and pinned sources](REFIT.md), Python 3.11+
and the released LF version of data/adaptive.csv. Choose a new JSON path.

~~~text
python -B -m unittest test_switches test_tied
python -B tied.py --source ./archives --snapshot ./minilm --output tied.json
~~~

## What changes

A neutral example has weight 0.5 in class 00 and 0.5 in class 11.
Each other example retains its class and unit weight. The objective is
convex and symmetric in the neutral logits. Averaging them cannot
increase the objective. At equality, grouping them adds log(2) to
their shared intercept and the neutral part of the conditional loss
adds a constant log(2) per neutral pair.

The grouped likelihood then has the ordinary three-class form.
Use the neutral slope as the reference and write a and b for the
benefit and harm slopes relative to it. Minimizing the sum of squared
slopes over common translations gives the following two penalties
before multiplication by 1/(2C).

- The three-class fit uses ‖a‖² + ‖b‖² − ‖a+b‖²/3.
- The four-class fit with identical neutral slopes uses ‖a‖² + ‖b‖² − ‖a+b‖²/4.

No intercept is penalized. The tied model thus applies a different
penalty to a classifier with the same grouped likelihood. Replacing
its labels with the original four outcomes also allows the neutral
slopes to differ.

## Numerical checks

The first implementation halted when the largest difference between
the two fitted neutral parameter vectors for FLAN-T5-XXL was about
1.18 × 10⁻⁹, above an initial 10⁻⁹ numerical check. We changed the
check to 10⁻⁸ and added a direct check on the ranking. The data,
solver settings and objective were unchanged. Forcing the two neutral
logits to their mean changed the score by less than 4 × 10⁻¹⁶ in the
study environment. The smallest gap across any half-quota boundary
exceeded 4.4 × 10⁻⁵. A separate local minimization using the grouped
penalty confirmed every half-quota action.

## Descriptive counts at half retrieval

Each model uses the same question and direct answer embeddings as
in the main archive comparison. Retrieval is assigned to 250 questions
within each cell of 500. Hit counts use normalized exact match.

| Generator | Three | Tied | Four |
|---|---:|---:|---:|
| FLAN-T5-XL | 798 | 793 | 794 |
| FLAN-T5-XXL | 901 | 900 | 905 |
| GPT-3.5-turbo-instruct | 1,060 | 1,060 | 1,061 |
| Total | 2,759 | 2,753 | 2,760 |

| Comparison | Different actions | Changed match | First wins | First loses | Net |
|---|---:|---:|---:|---:|---:|
| Tied minus three | 180 | 52 | 23 | 29 | −6 |
| Four minus tied | 382 | 87 | 47 | 40 | +7 |
| Four minus three | 396 | 97 | 49 | 48 | +1 |

The 9,000 pairs share 3,000 underlying questions. These counts trace one
sequence of comparisons. Interactions among estimation, regularization
and calibration limit attribution. See [the tangent comparison](SWITCHES.md)
for a different experiment using fixed calibrated logits.

# Qwen development threshold and paired intervals

Run these commands from the repository root with Python 3.10+ and NumPy 1.22+.
The five tests use synthetic examples. The second command reads only
`data/development.csv` and writes a new JSON file. Omit `--output` to print
the result.

```sh
python -B -m unittest test_historical
python -B historical.py --output historical.json
```

## Threshold selection

For each question let the gain from retrieval be `rag_proxy - base_proxy`.
Retrieve if `score_four >= threshold`. The candidates are the 500 distinct
scores and the next representable float above the maximum, which selects
no questions. For each candidate, set the gain of every unselected question
to zero and average over all questions within each dataset. Maximize the
equally weighted mean of the two dataset averages. Ties favor fewer
retrievals, then a larger threshold.

The maximum gain of 3.50 percentage points occurs at 249, 250 and 251 calls.
The selected threshold is `-0.026824646054591186`. It selects 47 of 100
TruthfulQA questions and 202 of 400 HaluEval questions. The script checks
each action against `transport` after selecting the threshold. Using
`-0.02682` literally would select 248 questions and give 3.375 points.

## Historical resampling

Preserve the CSV order within each dataset. The script checks the SHA-256
digest of the source after converting CRLF to LF. For each of 10,000
replicates, draw 100 questions with replacement from TruthfulQA and 400
from HaluEval. For dataset size `n`, replicate `i` from 0 through 9999 and
position `j` from 0 through `n - 1`, encode this string in UTF-8 without
a trailing newline.

```text
retrieval-utility-bootstrap-v1|{name}|{i}|{j}
```

Use exactly `TruthfulQA` or `HaluEval` for `name` and decimal integers
without padding. Read the full SHA-256 digest as an unsigned big-endian
integer and take its remainder modulo `n` as a zero-based row index.

Each sampled copy retains the original action. Reuse its two outcomes
for both comparisons. Subtract the direct answer score or the retrieval
answer score from the policy score. Average paired differences within
each dataset, then average the two dataset means in each replicate.
The reported limits use the 2.5th and 97.5th percentiles of the resulting
replicate means with linear interpolation.

| Comparison | TruthfulQA | HaluEval | Equal-weight mean |
| --- | --- | --- | --- |
| Policy minus direct | 3.00 [−5.00, 11.00] | 4.00 [0.50, 7.75] | 3.50 [−0.75, 7.75] |
| Policy minus full retrieval | 1.00 [−6.00, 8.00] | 11.25 [6.75, 15.75] | 6.125 [2.00, 10.375] |

Entries give the original paired difference and the 95% bootstrap interval
in percentage points. JSON also includes the mean of the bootstrap replicates.
These are descriptive development results. The same questions determined
the threshold and contributed to the estimates. The intervals omit uncertainty
from threshold selection and classifier fitting. They do not measure transfer
to new questions or compare the two label schemes at a fixed retrieval quota.

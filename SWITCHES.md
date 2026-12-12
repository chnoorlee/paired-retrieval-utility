# Which policy chose the other answer?

This post hoc description uses the [published archive
pairs](data/adaptive.csv) and normalized exact match. Each policy selects
250 of the 500 questions within each dataset and generator combination.
The [public replay](replay.py) supplies the rankings and tie rule. F denotes
the four-class policy, T the tangent approximation to that fitted policy and
C the separately fitted three-class policy.

Run from the repository root with Python 3.10 or later and NumPy 1.22 or
later. Omitting the output argument prints JSON to standard output. A
named output file must be new.

~~~text
python -B -m unittest test_switches
python -B switches.py --output switches.json
~~~

## Counts

For binary actions, either all three policies agree or exactly one differs.
Each record enters one category. A record has nonzero utility when the
direct and single-step answers differ in exact-match status. Even when
the two answers have different scores, unanimous decisions give all three
policies the same score. For a split decision, the policy that differs
wins if its answer scores higher than the answer chosen by both other
policies. It loses if its answer scores lower. Each such record counts
once. Net hits equal wins minus losses.

| Action pattern | Records | Nonzero utility | Wins | Losses | Net hits |
|---|---:|---:|---:|---:|---:|
| All agree | 8,518 | 2,069 | — | — | — |
| F alone differs | 112 | 26 | 13 | 13 | 0 |
| T alone differs | 100 | 24 | 14 | 10 | +4 |
| C alone differs | 270 | 63 | 33 | 30 | +3 |

The JSON reports each dataset and generator combination in cells, sums by
generator in models, and counts across all 9,000 paired records in total.
The same 3,000 questions appear for each of three generators.

## Reconstructing a pairwise difference

Two policies disagree precisely on rows where one of them alone differs.
For example, F and C disagree on 112 + 270 = 382 records. F wins on
13 + 30 = 43 and loses on 13 + 33 = 46. The other 293 disagreements
leave exact match unchanged. The net difference of −3 hits also equals
the difference between their category nets, 0 − 3. The script checks all
three pairwise reconstructions against direct counts of the chosen answer
scores in each cell. In pairs the first policy named receives the wins.

This accounting describes observed decisions on fixed prediction pairs.
It provides no causal attribution or statistical tests. The separate
synthetic check of the centered slope penalty in
[test_switches.py](test_switches.py) uses generated vectors only.

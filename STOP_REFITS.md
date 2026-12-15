# Leaving part of a retrieval budget unused

The original archive analysis [saved 146 and 149 calls](EXTENSIONS.md)
with the four- and three-class scores, respectively. We had seen those
results before designing this [exploratory follow-up](plans/stop_refits.md).
We ask how often the same rule saves calls or improves the hit count
when the development questions change.

## Comparisons

For each coding and generator, we rank questions by predicted benefit
probability minus predicted harm probability. The exact allocation takes
half of each dataset. The capped allocation retains only strictly positive
scores among those selections. Other questions keep the direct answer.
We leave unused calls in their original cell. The two codings can therefore
make different numbers of searches. A call denotes one retrieval path,
without assigning it a monetary or latency cost.

We repeated the [400 paired refits](STABILITY.md), including their training
and calibration draws. A fixed evaluation uses the original held questions.
A joint evaluation also resamples held questions and ranks all copies in
each cell. We use the same copy order and tie rules for both policies.
The cap minus exact hit count equals harms avoided minus benefits missed
on skipped calls. All draws contribute, including those with no savings.
The tables report means with empirical 2.5th and 97.5th percentiles by
linear interpolation. Fractions of a call or a hit can arise from averaging
or interpolation. Direction counts give positive, zero and negative changes.
The ranges describe variation conditional on the answer pairs, features
and fitting recipe. They do not establish future performance.

## Archive results

Across 18 equal cells there are 9,000 decisions on 3,000 questions. Each
exact allocation uses 4,500 retrieval calls. We sum over all cells within
each draw before computing the ranges. Hits are exact matches.

| Evaluation | Coding | Calls saved [range] | Draws saving calls | Extra hits over exact [range] | Directions |
|---|---|---:|---:|---:|---:|
| Fixed | Four | 115.13 [17.0, 239.0] | 398 | +6.94 [−1, 18] | 354 / 23 / 23 |
| Fixed | Three | 120.69 [20.0, 251.0] | 398 | +7.37 [−1, 19] | 366 / 17 / 17 |
| Joint | Four | 117.54 [12.9, 235.4] | 395 | +6.93 [−4, 21] | 320 / 28 / 52 |
| Joint | Three | 123.01 [13.0, 249.1] | 396 | +7.16 [−5, 20.05] | 327 / 19 / 54 |

| Evaluation | Coding | Cap minus exact, pp [range] | Cap minus direct, pp [range] |
|---|---|---:|---:|
| Fixed | Four | +0.077 [−0.011, +0.200] | +8.127 [+7.678, +8.534] |
| Fixed | Three | +0.082 [−0.011, +0.211] | +8.084 [+7.655, +8.467] |
| Joint | Four | +0.077 [−0.044, +0.233] | +8.134 [+7.244, +9.045] |
| Joint | Three | +0.080 [−0.056, +0.223] | +8.087 [+7.244, +8.944] |

The capped policies exceeded the pooled direct hit count in every draw.
Savings arose exclusively in GPT cells. Natural Questions and TriviaQA
together accounted for 96.0% and 95.4% of all calls saved over the joint
draws for four and three classes, respectively. The other GPT cells
occasionally left calls unused. On GPT alone, the joint gains over direct
answers were +0.858 [−0.234, +1.967] and +0.847 [−0.367, +1.967] percentage
points. The pooled comparison therefore cannot establish a gain for
every generator. Relative to filling the quota, both codings sometimes
lost hits even as they saved calls.

## PopQA results

Each generator has 3,200 questions, 1,600 calls at the exact quota and
token hits as the outcome. The original fits used the full half quota for
both codings and both generators. All four combinations had zero median
savings after refitting.

| Generator | Evaluation | Coding | Calls saved [range] | Draws saving calls | Change in hits from exact [range] | Directions |
|---|---|---|---:|---:|---:|---:|
| Qwen | Fixed | Four | 128.86 [0, 814.5] | 181 | −5.27 [−33.025, 1] | 14 / 225 / 161 |
| Qwen | Fixed | Three | 128.52 [0, 817.25] | 181 | −5.23 [−34.025, 0.025] | 10 / 226 / 164 |
| Qwen | Joint | Four | 130.17 [0, 832.725] | 183 | −5.20 [−30.075, 2.025] | 15 / 227 / 158 |
| Qwen | Joint | Three | 129.58 [0, 826.9] | 185 | −5.29 [−35.025, 1] | 17 / 222 / 161 |
| SmolLM2 | Fixed | Four | 1.58 [0, 0] | 3 | +0.018 [0, 0] | 3 / 397 / 0 |
| SmolLM2 | Fixed | Three | 1.91 [0, 0] | 4 | +0.020 [0, 0] | 4 / 396 / 0 |
| SmolLM2 | Joint | Four | 1.69 [0, 0] | 3 | +0.038 [0, 0] | 2 / 398 / 0 |
| SmolLM2 | Joint | Three | 1.98 [0, 0] | 4 | +0.033 [0, 0] | 3 / 397 / 0 |

| Generator | Evaluation | Coding | Cap minus direct, pp [range] | Directions |
|---|---|---|---:|---:|
| Qwen | Fixed | Four | +2.877 [+1.687, +3.626] | 400 / 0 / 0 |
| Qwen | Fixed | Three | +2.873 [+1.719, +3.595] | 400 / 0 / 0 |
| Qwen | Joint | Four | +2.870 [+1.468, +3.876] | 400 / 0 / 0 |
| Qwen | Joint | Three | +2.865 [+1.467, +3.844] | 400 / 0 / 0 |
| SmolLM2 | Fixed | Four | −1.042 [−2.095, −0.094] | 6 / 0 / 394 |
| SmolLM2 | Fixed | Three | −0.956 [−2.063, −0.030] | 6 / 4 / 390 |
| SmolLM2 | Joint | Four | −1.035 [−2.313, +0.220] | 19 / 1 / 380 |
| SmolLM2 | Joint | Three | −0.951 [−2.345, +0.406] | 22 / 1 / 377 |

Qwen lost hits on average relative to using all 1,600 calls even though
it consistently gained over direct answers. SmolLM2 rarely stopped early.
Its few nonzero savings lie beyond the central range. A positive predicted
gain did not reliably protect either generator from losses against its
stronger comparison.

## Replay and refitting

Run from the repository root with NumPy 2.4.4 and fresh output paths.
The numerical replay requires no estimator, model or text files beyond
the existing study CSVs. The tests independently rebuild both comparisons
and call counts from the masks, signs and binary outcomes, and check the
original fits against [data/caps.json](data/caps.json).

~~~text
python -B stop_refits.py --output replay-stop.json
python -B -m unittest test_stop_refits
~~~

Run `python -B plot_stopping.py stopping.pdf` with Matplotlib to reproduce the scatter plots of joint draws and the original fits.

Compare the output JSON with [data/stop_refits.json](data/stop_refits.json).
Each generator in [data/stop_refits.npz](data/stop_refits.npz) stores one
bit per question, set only when the score was strictly positive. Use
`np.unpackbits(array, axis=-1)` to recover axes for 400 draws, two codings
(four then three) and questions in the generator's CSV order. The
[exact-quota masks](data/stability.npz) identify the top half on each
evaluation panel. For joint draws, index the signs and the paired outcomes
with the same resampled question indices before intersecting the signs
with the joint mask. The output includes all 18 archive cells, separate
generator summaries and the pooled archive. Fields ending in `_pp` divide
the hit difference by all evaluation positions and multiply by 100.

To repeat the archive fits from source, follow [REFIT.md](REFIT.md) for
input acquisition and package versions. Build the local feature cache with
the archive-only command in [STABILITY.md](STABILITY.md). The following
command reads that cache, writes checked draw files to a new directory,
then writes packed signs and the archive summary.

~~~text
python -B stop_refits.py --archive-only --fit ./new-cache --work ./stop-work --jobs 2 --save archive-stop.npz --output archive-stop.json
~~~

Omit `--archive-only` to use a prepared directory for all five generators,
which requires the original PopQA features and development labels as
described in [STABILITY.md](STABILITY.md). These are absent from the
release. The numerical replay above covers both PopQA generators.

The fitting script reuses the exact-quota fitting functions and fails on
any changed exact-quota selection or a temperature error of at least
1e-5. In our run all 4,000 fitted temperatures and both panels of exact
selections matched the prior refits exactly. Repeating the first two
archive draws from the independently rebuilt feature cache reproduced
all signs. Small numerical differences in other environments can alter
selections near the cutoff or signs near zero.

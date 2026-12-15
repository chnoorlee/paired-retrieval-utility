# Exploratory stopping-rule refits, 15 December 2026

We know the original half-budget comparisons, including the concentration
of unused calls in the GPT NQ and TriviaQA cells, and the results of the
[exact-quota refits](stability.md). This follow-up tests sensitivity of
that observation to the development questions. It is exploratory.

Repeat the same 400 paired draws and the same models, calibration,
stratification, score, ordering and metrics as in the exact-quota refits.
Check exact-quota selections against the stored masks for every draw.
Evaluate both codings on both the original test questions and the jointly
resampled test questions. Keep only strictly positive scores among those
selected at the half quota in each cell. No tuning or reallocation of
unused calls. Retain draws with no savings and all sign directions.

For each coding record calls saved relative to exact half, net hits gained
against exact half and against direct answers, and hit-rate differences
in percentage points. Report means, empirical central 95% ranges and
counts of positive, zero and negative changes. Separate avoided harms and
foregone benefits on skipped calls. Report the 18 individual archive cells,
archive generators and pooled archive. Also run the two PopQA generators
separately if feasible within the available compute window. The archive
has priority. Use the same rules at every site. Show the original fit
beside the draw summaries for context.

These are conditional sensitivity analyses on fixed answer pairs. No
claim of equivalence, future savings or a confidence guarantee follows.

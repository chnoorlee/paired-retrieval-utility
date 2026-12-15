# Refit sensitivity plan, 15 December 2026

This exploratory extension was designed after inspecting the original results.
It does not change the previous fits, primary endpoint or paired test intervals.
The target is 400 draws (reduce or extend based only on compute time, in even
blocks). Seed 20261215. Use PopQA token hits for each generator separately
and exact matches for the three archive generators pooled over 18 equal cells.
Start by checking the original full-data decisions against the released scores.

For each replicate resample training, calibration and evaluation questions
with replacement independently within source dataset and split. Keep each
stratum size, and use the same index draw across controllers and generators
on the same questions. Fit the scaler on the resampled training rows.
Refit the two multinomial probes at C = 0.001. Refit each scalar temperature
on its calibration draw. If a training class is absent, stop and document.
Absent classes in a calibration draw contribute no terms to its mean loss.

Allocate exactly half of each test dataset per generator after reranking.
Report the four-minus-three difference on the fixed test set and with the
additional test resample, including empirical central 95% ranges. Measure
the fraction of fixed-test decisions that change when switching labels on
one draw and, separately, when switching between two independent draws for
the same labeling (disjoint successive pairs). Report all directions and ties.
These are sensitivity distributions conditional on available answers,
features, splits and training recipe, with no equivalence test.

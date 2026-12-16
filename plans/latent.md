# Learning two neutral logits without neutral sublabels

16 December 2026. This local plan precedes the new fits. The held
outcomes and earlier comparisons are known. This is exploratory and
we will report all five generators regardless of direction.

Use each original unresampled training split and train-only standardized
features. Keep the original held pairs and tie keys. No calibration,
temperature tuning or model selection on held outcomes. At unit
temperature compare three classes, the half-weight symmetric fit,
four logits with the two neutral probabilities summed inside the log,
and the original supervised four classes. In each fit use unpenalized
intercepts and the sum of squared slope norms divided by 2C with
C = 0.001, added to the summed negative log likelihood.

For the grouped loss check the gradient by central differences.
Use L-BFGS from the symmetric fit and six asymmetric starts. For each
seed 0 through 5 use NumPy default_rng([20261216, seed]) to perturb
the neutral slopes in opposite directions by a Gaussian vector scaled
to norm 0.05 for even seeds or 0.5 for odd seeds. Offset their
intercepts by +0.5 and -0.5. Minimize the objective divided by the
training count. Report convergence, objective and neutral separation.
Among converged starts select the smallest penalized training objective,
breaking ties within 1e-12 on the mean scale in start order.
The loss is nonconvex. This search cannot establish global optimality.

Rank by benefit probability minus harm probability. Count held successes
at exactly half retrieval per cell using the published endpoints. Report
action changes and wins and losses between the supervised and latent
policies. Keep the two PopQA generators and the archive distinct.
No significance test or inference about new generators is planned.

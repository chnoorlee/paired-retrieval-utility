# A tied-neutral diagnostic for the archive

12 December 2026. This is a post hoc diagnostic. The archive results,
including those for the tangent and uncalibrated controls, are known.
We specify this additional fit before computing it. It has no bearing on
the planned analyses, uses no PopQA material and will be reported regardless
of direction.

At unit temperature, fit four logits to the original archive training
questions with half of each neutral example's weight on each neutral
class. Keep benefits and harms unchanged. Use the existing embeddings,
training standardization, C, solver and stopping rule. This objective
is symmetric in the two neutral logits. Verify their equality numerically
and check that example weights preserve the total mass. The resulting
grouped classifier has one neutral slope and the four-logit slope penalty.
The extra loss on neutral examples is constant at the symmetric optimum.

Using the published, uncalibrated three- and four-class scores, compare
three policies at 250 retrievals per 500-question cell. First replace
three classes by the symmetric fit. Then replace the symmetric targets by
the actual four labels. Report all three pairwise action and exact-match
differences, the selected hit counts, and generator and pooled totals.
Use the same tie rule. Do not optimize the budget, calibrate the new model,
test for significance or attribute nonlinear interactions to unique causes.
These changes describe one path through a family of estimators.

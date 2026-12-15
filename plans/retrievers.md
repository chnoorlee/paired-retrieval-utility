# Supplementary retrieval-side sensitivity analysis

The old generator scores and main results were known at design time. This
is an exploratory analysis, not a new independent test. No controller is
refitted or selected here. Questions are the 3,200 aligned PopQA items in
the same order and corpus is the 523,927 Simple English Wikipedia passages
in GENERATION.md. Use the original BM25 search with its original tie break,
a full-corpus cosine search with sentence-transformers/all-MiniLM-L6-v2
(1110a243fdf4706b3f48f1d95db1a4f5529b4d41, title then body, maximum 256
WordPieces incl. special tokens, mean over nonpadding tokens, L2 normalize),
and equal-weight reciprocal-rank fusion with constant 60 and 50 results per
list, or all if fewer, absent contributions zero. Break equal scores by
lexicographic passage ID. Take the first five passages per method before
generator-specific packing. Count a question once if any nonempty reference
alias occurs as a consecutive normalized token sequence within any one
title or any one body (no cross-boundary matches, same normalization as
the original token endpoint). Report all-question coverage and coverage
on the four original half-budget selections (two generators x two class
schemes). Report paired changes vs BM25 and flag that alias presence
neither ensures support nor measures downstream accuracy. No generated
answers are modified. Only anonymized question-level numerical indicators
and code, not passage or benchmark text, will be published.

## Additional matched generation after the retrieval plan was written

Before inspecting the dense or hybrid results, specify a second contrast.
At 50% coverage on PopQA, compare four versus three under each of the
three retrievers, holding the previously generated direct answers and
the score rankings fixed. The original Qwen masks differ on 12 rows.
Use only these rows for new generations. For each retriever use the same
question order as the source cohort restricted to disagreements, in
batches of 8 and 4. Recompute BM25 to check any effect of rebatching.
Use the original precision, attention, chat template, ranked whole-passage
packing, decoding and alias rule from GENERATION.md. Do not select rows
based on the original answer hit indicators. Report wins, losses and
score-neutral disagreements under each retriever. Common actions cancel
in the within-retriever policy difference if both paths for an item are
held fixed across policies. No estimate of each policy's full hit total or
the effect of changing the retriever on overall QA performance is possible.
If the exact SmolLM2 weights are available and compute permits, repeat on
the corresponding 86 items in matched batches, flagging all environment
differences. All new comparisons are exploratory.

## Local execution details for the optional SmolLM2 comparison

The Qwen and alias-coverage results are known. Before generating new
SmolLM2 answers, fix consecutive batches of four and a final batch of two
in the original order restricted to the 86 controller disagreements.
Use the same batches for all three retrievers. The original batch size
of 32 on an RTX 5090 exceeds the memory budget on the local RTX 5070
Laptop GPU. Retain the original native bfloat16, SDPA, left padding,
seed, chat template, token limits and decoding. Check all eight model
files against the original SHA-256 digests. Compare the repeated BM25
responses and hit flags to the original outputs. Hardware, software
and batch composition change together, so any differences cannot be
attributed to a single factor. Hold the original direct hit flags and
policies fixed. Summarize each generator separately.

The four-item run ended with a CUDA out-of-memory error before finishing
dense retrieval. It produced no final results table. Repeat all three
retrievers from the beginning with consecutive batches of two, releasing
unused GPU cache after each batch. Retain all other settings. Exclude
the incomplete run.

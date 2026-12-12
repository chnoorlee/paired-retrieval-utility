# HaluEval source-answer diagnostic

The development study uses a proxy based on reference entailment. To
check it on answers with benchmark labels, we also score the two original
HaluEval candidates for each of the same 400 HaluEval questions. Labels
are those supplied by HaluEval. The direct and retrieval generations
are not used for this diagnostic.

Run `python -B supplement.py candidates` to reproduce the table from
[data/source_candidates.csv](data/source_candidates.csv) and check that
the hashed IDs match [development.csv](data/development.csv). The SHA-256
of the candidate file with LF line endings is
`1eccde858c5e1cf0d97120d081761b61eb00294e9fe23607dd9b4a776b04c273`.

Each score column gives a probability of entailment. The suffix
`correct` or `incorrect` identifies the source candidate. The premise
is the knowledge field. The raw hypothesis uses the candidate text alone.
For the contextual hypothesis, substitute the question and candidate in
these two lines.

~~~text
Question: {question}
Proposed answer: {answer}
~~~

We used [DeBERTa-v3-base-mnli-fever-anli at revision
6f5cf0a](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli/tree/6f5cf0a2b59cabb106aca4c287eed12e357e90eb)
in float32 on CPU in batches of eight. All 1,600 scores were available,
with no truncation. For this check accept a candidate at probability
0.5 or higher. The area under the receiver operating characteristic
curve (AUROC) compares every positive candidate with every negative,
giving half credit for ties.

| Hypothesis | Correct accepted | Correct rejected | Incorrect accepted | Incorrect rejected | AUROC |
|---|---:|---:|---:|---:|---:|
| Raw | 315 | 85 | 103 | 297 | 0.8104 |
| Contextual | 215 | 185 | 103 | 297 | 0.7498 |

Each format scores the same candidates. These figures cannot estimate
the error rate for model-generated answers. Review both formats as a
development diagnostic. The proxy scoring procedure remains fixed.

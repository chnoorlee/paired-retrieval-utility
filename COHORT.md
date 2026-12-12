# PopQA cohort and relation counts

This optional check requires Python 3.10+, NumPy 1.22+, both numeric release
tables (`data/popqa.csv` and `data/replication.csv`), and a local copy of
the [pinned PopQA TSV](https://github.com/AlexTMallen/adaptive-retrieval/blob/8172ab04794a1651488207c230286b0b3786d736/data/popQA.tsv).
Use the original file bytes with SHA-256
`9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b`.
Run from the repository root.

```sh
python -B cohort.py --source ./popQA.tsv --output relations.json
```

Omit `--output` for standard output. A named output must be new.
Use `--data-dir` to supply another directory containing both CSV files.
The script runs offline.

## Cohort reconstruction

The [analysis plan](plans/popqa.md) specifies the sampling rules. After
checking the source hash and 14,267 distinct row IDs, the script normalizes
questions with NFKC and case folding, replaces runs of nonword characters
and underscores with spaces and strips the result. It removes blanks,
rows with empty subject names and every occurrence of a repeated normalized
question. The public replay assumes that comparison with the 2,200
development questions removes zero additional rows. The public TSV alone
cannot independently verify this assumption.

Within each subject ID the first eligible row in ascending SHA-256 order
of `row|` plus row ID survives. The first 3,200 subjects in ascending
SHA-256 order of `subject|` plus subject ID form the ordered cohort.
All string hashes use UTF-8. Both tables must pass the schema and size
checks in [replay.py](replay.py). Each row must match the expected
SHA-256 of the row ID and of `tie|` plus row ID at that position.
Qwen's `score_low_popularity` must equal the negative of the source
integer `s_pop`.

## Reading the output

The JSON records cohort counts and the overlap assumption. Both studies
undergo alignment checks. The `measures` section tabulates Qwen hits for
`token`, `verbatim` and `exact`. Each `relations` object is ordered by
`prop_id` as a string. Each entry gives the question count `n` and hit
counts for direct answers (`base`), universal retrieval (`rag`),
`four_50` and `three_50`. The latter two each select 1,600 rows across
the full cohort by descending score and then ascending tie digest.
Relation counts are computed after selection.

The counts describe the released numeric outcomes. This check does
not regenerate answers, re-score text or test subgroup effects.
Run the synthetic tests without source data with
`python -B -m unittest test_cohort -v`.

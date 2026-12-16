# A fixed answer key and three retrievers

The [analysis plan](plans/openbook.md) was published in commit 43dc116.
Commit fdc7d8d records the move to CPU and the retrieval digest before
generating any predictions. After examining the initial test results we
found that an unconditional call to tie_weights had overwritten the
separate trained output projection. The predictions, fitted scores and
outcome contrasts of that run are invalid. Do not use df5fc74 as a
release. See [the correction](plans/openbook.md) published in fe9ca41.
We regenerated all arms in a fresh directory and refitted all heads.
The corrected evaluation uses the same questions and keys. It does not
constitute an independent blind test. The input scripts verify the
dataset and model files by SHA-256.

## Recalculate the comparisons

Run `python -B openbook.py` with NumPy from the repository root. Each
row of [the replay data](data/openbook.csv) contains tie and group
hashes, five binary indicators of correctness, direct uncertainty and
twelve fitted scores. Hashes can be linked to public records. The
four-letter predictions, keys, question text and hidden states are not
distributed. The tie hash is SHA-256 of tie|ID. The group hash is SHA-256
of group|index for the designated fact's zero-based position.

## Rebuild in a separate directory

Use a fresh directory WORK for a single run. Place the upstream files as follows.

- WORK/inputs/[OpenBookQA-V1-Sep2018.zip](https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip)
- WORK/flan/ files listed in FLAN from [FLAN-T5-base](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2)
- WORK/encoder/ files listed in refit_archive.ENCODER from [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

The local environment used Python 3.14.3, SQLite 3.50.4 with FTS5, NumPy
2.4.4, SciPy 1.17.1, scikit-learn 1.8.0, Transformers 5.6.2, Accelerate
1.13.0 and Tokenizers 0.22.2. Generation used PyTorch 2.12.0+cpu without
torchvision, CPU bfloat16, eager attention and 12 threads. Set
OPENBLAS_NUM_THREADS=1 and TOKENIZERS_PARALLELISM=false. For ranking and
fitting use one OpenMP thread. For generation use OMP_NUM_THREADS=12,
MKL_NUM_THREADS=12, ONEDNN_PRIMITIVE_CACHE_CAPACITY=16, KMP_BLOCKTIME=1
and OMP_WAIT_POLICY=PASSIVE. Each command starts a fresh process.

    python -B openbook_prepare.py rank WORK --encoder WORK/encoder
    python -B openbook_check.py reference WORK
    python -B openbook_check.py mapped WORK
    python -B openbook_prepare.py generate WORK
    python -B openbook_prepare.py fit WORK
    python -B openbook_prepare.py score WORK --freeze plans/openbook_freeze.json
    python -B openbook.py --input WORK/openbook.csv

The two check commands compare the full 32,128 first-step logits on
each of the first eight training questions. The reference uses the
Transformers T5ForConditionalGeneration.from_pretrained loader and a
state dictionary decoded with byte offsets into the original file.
The header ends on an unaligned byte boundary. Do not round its length
to a multiple of four. The warning that the distinct output projection
will remain separate is expected. The second command uses the study's
loader and requires exact equality with the saved array. The observed
SHA-256 of the float32 array in little-endian order was
fb1f56d86eeaa3b88e2b24ba28488d6995022c5f6ec9e63ff80d6566ba150b8d.

The generator overwrites WORK/flan-bf16.bin and resumes from local
per-arm checkpoints. Never run two jobs in the same directory. The
score command first verifies the retrieval order, hidden states,
predictions and fitted scores against the published receipt, then
extracts the test answer labels from the official files. Floating-point
differences across systems may prevent an exact match. For a separate
replication with the same retrieval digest, save and compare the new
WORK/freeze.json before scoring with that file as the lock. Report any
differences. Do not replace the original receipt.

The filtering pertains only to the learned controllers. OpenBookQA
appears in the [Flan task inventory](https://github.com/google-research/FLAN/blob/main/flan/v2/flan_collection_info.csv#L86).
This test does not establish absence of exposure during model training.

## Corrected results

[The corrected ranking receipt](https://github.com/chnoorlee/paired-retrieval-utility/tree/ff8786820ac010528c9204eab27ea99cdb6b256b)
was published before rescoring. The SHA-256 of the resulting replay CSV
is dc9cd975113c0d21074729bd0cbaaddce7dfd07d7c19644826ff0760ce1f7549.

Direct decoding got 233 of 500 questions right. All uses 500 attempts,
Uniform is the expected correct count under 250 uniformly chosen attempts,
and Low uses the 250 least confident direct answers. Helps and harms
compare All with direct. The random context is a control.

| Context | All | Uniform | Low | Helps | Harms |
|---|---:|---:|---:|---:|---:|
| random | 225 | 229 | 226 | 22 | 30 |
| bm25 | 262 | 247.5 | 247 | 75 | 46 |
| dense | 275 | 254 | 258 | 83 | 41 |
| hybrid | 283 | 258 | 261 | 83 | 33 |

Each controller gets exactly 250 attempts. Stem filters exact normalized
stem overlaps across splits. Disjoint also removes development and
training examples sharing a designated test fact. A row containing
'to' reuses the source allocations on a different retriever. Hybrid
denotes reciprocal rank fusion. Changed counts all differing actions.
W/L counts correct answers gained and lost by Four relative to Three.

| Filter and retrieval | Four | Three | Changed | W/L | Net | Reranked 95% (count) | Fixed by fact 95% (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| stem bm25 | 254 | 254 | 16 | 3/3 | 0 | [-6, 4] | [-1.00, 0.98] |
| stem bm25 to dense | 262 | 260 | 16 | 2/0 | 2 | [-4, 4] | [0.00, 1.01] |
| stem bm25 to hybrid | 270 | 270 | 16 | 2/2 | 0 | [-4, 4] | [-0.81, 0.80] |
| stem dense | 261 | 265 | 18 | 1/5 | -4 | [-7, 5] | [-1.80, 0.00] |
| stem hybrid | 263 | 263 | 6 | 0/0 | 0 | [-4, 3] | [0.00, 0.00] |
| disjoint bm25 | 245 | 245 | 16 | 2/2 | 0 | [-4, 5] | [-0.80, 0.80] |
| disjoint bm25 to dense | 255 | 253 | 16 | 3/1 | 2 | [-3, 6] | [-0.40, 1.21] |
| disjoint bm25 to hybrid | 259 | 258 | 16 | 3/2 | 1 | [-4, 5] | [-0.61, 1.04] |
| disjoint dense | 261 | 260 | 14 | 2/1 | 1 | [-3, 7] | [-0.41, 0.95] |
| disjoint hybrid | 258 | 262 | 14 | 0/4 | -4 | [-7, 2] | [-1.63, -0.19] |

The planned main comparison was stem BM25. Eight exchanges in each
direction yielded three wins and three losses. Its question interval
corresponds to [-1.2, 0.8] percentage points. All intervals are paired
percentiles over 10,000 draws with fitted scores held fixed. Reranking
resamples questions and reapplies the quota. The other calculation
resamples 417 designated facts as whole groups and retains the original
actions. The latter changes both the sample size and the realized search
rate. Only the fixed-action interval for disjoint hybrid excludes zero,
favoring Three. The intervals are pointwise, with no multiplicity
adjustment. Neither a general advantage nor equivalence follows.

## Matched sample sizes

We specified this [post hoc check](plans/size.md) after seeing both
filter results. Run `python -B openbook_size.py` to replay it. To regenerate
the decisions from a directory that matches the corrected receipt, use
the fitting environment above and a new output path.

    python -B openbook_size.py --rebuild WORK --masks new.npz

For each of 400 draws, we retained 3,350 training and 358 calibration
rows from the stem-filtered splits uniformly without replacement.
The retrievers and both label schemes share each draw. All controllers
were refitted. We retained all 500 test questions at a quota of 250.
The table compares the resulting counts with those after removing
questions sharing test facts. The last column counts draws at or below
the fact-filtered value. Net is the within-draw Four minus Three count.

| Retriever | Policy | Mean | Central 95% | Fact filter | At or below out of 400 |
|---|---|---:|---:|---:|---:|
| bm25 | four | 252.6050 | [245, 259] | 245 | 13 |
| bm25 | three | 252.9500 | [246, 260.025] | 245 | 7 |
| bm25 | net | -0.3450 | [-4, 2] | 0 | 280 |
| dense | four | 262.6525 | [257, 268] | 261 | 132 |
| dense | three | 262.2525 | [256, 268.025] | 260 | 110 |
| dense | net | 0.4000 | [-4, 4] | 1 | 292 |
| hybrid | four | 265.0875 | [259, 271.025] | 258 | 5 |
| hybrid | three | 264.5825 | [259, 271] | 262 | 110 |
| hybrid | net | 0.5050 | [-3, 4] | -4 | 3 |

This exercise describes sensitivity to the selected development rows.
It does not estimate a causal effect of shared facts. Related examples
may also differ in topic and difficulty. The ranges describe subsets of
the observed development data and exclude test sampling uncertainty.

The Boolean mask in data/openbook_size.npz has axes draw, retriever
(BM25, dense, hybrid), scheme (Four, Three) and CSV row. One means
retrieve. The tie array stores within-file ranks of the tie hashes.
The SHA-256 of the uncompressed C-order Boolean mask is
8b657fb22ef4aaac2b3cad7f70bec1a56213d7e58e1db89f324e7cc1e68e7ef0.

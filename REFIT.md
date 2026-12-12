# Refit the archive controllers offline

[refit_archive.py](refit_archive.py) independently rebuilds all 12 score
columns and the four outcome columns of [data/adaptive.csv](data/adaptive.csv)
from the published response pairs, benchmark questions and a frozen sentence
encoder. It does not invoke an answer generator or retriever. Use
[replay.py](replay.py) for the subsequent policy comparisons and intervals.

## Inputs

Obtain the two tarballs from the [official Adaptive-RAG release at commit
0c88670](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb)
and put them together in a local folder. Leave them compressed. The [original
study](https://aclanthology.org/2024.naacl-long.389/) describes the systems that
produced the answers. Separately obtain the six files below from the
[all-MiniLM-L6-v2 snapshot at revision
1110a24](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
and put them together in a second directory. Use actual files for large
objects, including model.safetensors. Check the upstream terms for each source.

| File | SHA-256 |
|---|---|
| processed_data.tar.gz | 6482d1c567f7a9f169e96f01c1c5c85328026c8c8c88f2116f48482c2a1c7db9 |
| predictions.tar.gz | 56f49ead6689ae85020662592bb1ee24aaf73573fa4cb51a8fec56d2b1d987f8 |
| model.safetensors | 53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db |
| config.json | 953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41 |
| tokenizer.json | be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037 |
| tokenizer_config.json | acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b |
| special_tokens_map.json | 303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3 |
| vocab.txt | 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3 |

## Environment and execution

Use Python 3.11 or later. The study used Python 3.14.3 and the following
package versions. Its PyTorch build was 2.12.0+cu126 and ran the encoder on
CPU. A GPU is unnecessary. With the files and packages already local, the
verification command runs offline and does not write any benchmark or model
files. Run the following from the repository root, replacing the two
example directory names as needed.

~~~text
python -m pip install numpy==2.4.4 scipy==1.17.1 scikit-learn==1.8.0 threadpoolctl==3.6.0 torch==2.12.0 transformers==5.6.2 tokenizers==0.22.2 safetensors==0.7.0
python -B -m unittest test_refit_archive
python -B refit_archive.py --source ./archives --snapshot ./minilm
python -B replay.py --study adaptive --output adaptive-results.json
~~~

The refit accepts an optional --published path to a copy of the reference CSV.
Its SHA-256 with LF line endings is
604db5cfc6410940b99889aeb71eaf793dc060e74c8467e9840825e7e4c5879f.
The archive and encoder hashes are enforced before data processing.
The CSV is compared by contents to allow diagnostics on another copy.

## Checks and scope

1. The reader streams only the named regular archive members into memory.
   The question splits and answer IDs must match the [analysis plan](plans/adaptive.md).
   Both copies of the duplicated development question are excluded before
   splitting 2,398 fitting and 600 calibration questions. All 3,000 held-out
   questions are retained.
2. The first pass uses development answers and reference keys, plus the
   held-out questions and direct predictions. It encodes questions and
   direct answers separately in batches of 32, with a maximum of 256 tokens.
   It applies attention-mask mean pooling and unit normalization to each,
   then joins the two 384-dimensional vectors. Training-only scaling,
   logistic fitting, temperature calibration and ridge fitting are repeated
   separately for each generator. Temperature values are printed in the order
   of the named models. Fits close to 0.05 or 20 warrant a boundary check.
3. Only after all three sets of scores have been computed does a second
   pass load held-out single-step answers and references. The script requires
   ID alignment, consistent references and exact agreement on all 36,000
   binary outcomes. It compares 108,000 score entries and checks the 648
   top sets formed by 18 dataset and generator combinations, 12 scores
   and three retrieval quotas.
4. The original CPU embedding run used two threads. This reconstruction
   uses one. Floating-point operations can vary by library build, processor
   and thread count. A discrepancy above 0.00001 in any score or a different
   selection at any observed quota fails the check. The script also reports
   changed rank positions. Even changes away from these cutoffs can matter
   in bootstrap resamples. Use the released scores to reproduce the reported
   bootstrap intervals.

In a full local reconstruction with the software versions above, all 36,000
outcomes agreed. The maximum absolute score difference was zero across all
108,000 scores. No rank position or selected set changed. This checks the
computations on the same inputs and software environment. It does not
establish the correctness of the answers or generalization to new questions.

The archive analysis compares the direct and single-step pipelines including
prompt differences. It does not reproduce the original authors' classifier.
The separate checks for question overlap with other studies require those
studies' inputs and are outside this archive-only reconstruction.

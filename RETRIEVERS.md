# Retrieval sensitivity on PopQA

[Design and follow-up](plans/retrievers.md) · [Original prompts, source and index](GENERATION.md)

Run `python retrievers.py` for the numerical comparisons. The default
uses only Python 3.10+ and NumPy. The reader checks identity and order
against the two released PopQA score tables and recomputes both sets of
half-budget decisions. Run `python -m unittest test_retrievers` to test
the matching rule, ties, rank fusion, alignment and released results.

## Presence of reference aliases before packing

Each row in `data/retrieval.csv` has a question digest and three binary
indicators. A 1 means at least one complete normalized reference alias
appears in one title or one passage body among the first five results.
Normalize with NFKC and case folding, replace each sequence of non-word
characters or underscores by a space, trim and compare consecutive whole
tokens. Empty aliases, matches across fields and matches across passages
do not count. The test uses the complete retrieved fields even if prompt
packing or the dense encoder would truncate the text.

| Questions | N | BM25 | Dense | Hybrid |
|---|---:|---:|---:|---:|
| All | 3,200 | 832 | 835 | 910 |
| Qwen four | 1,600 | 286 | 286 | 312 |
| Qwen three | 1,600 | 287 | 289 | 314 |
| SmolLM2 four | 1,600 | 330 | 335 | 363 |
| SmolLM2 three | 1,600 | 313 | 318 | 347 |

Across all items, dense search introduces 243 new matches and loses 240
relative to BM25. Hybrid search introduces 187 and loses 109. The subset
counts use the original controllers with unchanged rankings. Alias
presence is a lexical check. It cannot establish factual support, use of
evidence, or success of the answer generator.

## Rebuilding the search

The optional check needs a local copy of the original PopQA TSV,
a locally prepared SQLite corpus and a local
[all-MiniLM-L6-v2 snapshot](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
The code verifies the input and encoder checksums. See [GENERATION.md](GENERATION.md)
for source processing. Preserve dump order, then increasing passage
offset within a page. Use a `passages` table with an integer primary
key `rowid` and the text columns `chunk_id`, `title`, and `text`.
Include the full-text index, for example after populating the table

~~~sql
CREATE VIRTUAL TABLE passages_fts USING fts5(
    title, text, content='passages', content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);
INSERT INTO passages_fts(passages_fts) VALUES ('rebuild');
~~~

For an independently built SQLite file, the reader checks a SHA-256
digest over the three UTF-8 text fields in the order shown above, each
prefixed by its byte length as an unsigned 8-byte big-endian integer,
in ascending rowid order. An exact byte match to the original database
also passes. The release excludes the corpus, questions, answers and
model files.

~~~sh
python retrievers.py --rebuild --source popQA.tsv --index passages.sqlite3 --snapshot path/to/minilm
~~~

The original run used Python 3.14.3, SQLite 3.50.4, PyTorch 2.12.0+cu126,
Transformers 5.6.2 and tokenizers 0.22.2 on an RTX 5070 Laptop GPU.
The rebuild needs Python 3.11+ and CUDA. Set RAYON_NUM_THREADS=4 to
limit tokenizer workers. Numeric differences on other hardware may
affect ranks near ties. The check compares all 9,600 indicators.

The BM25 ranking follows [GENERATION.md](GENERATION.md) with ties
resolved by ascending passage ID. All 3,200 top-five lists matched the
original generation logs. The dense search embeds each stripped question
and each title followed by one newline and its passage. The input limit
is 256 WordPieces including special tokens. The forward pass uses FP16
and scaled dot-product attention. Mean pooling over non-padding tokens,
L2 normalization and the exhaustive matrix product use FP32. Passage
and query batch sizes are 256 and 64 respectively. Equal scores use the
same passage ID ordering. Both systems returned 50 unique passages per
question. For hybrid search, sum the reciprocal of 60 plus the one-based
rank over lists in which the passage occurs, assigning zero for absence.
Resolve equal sums by ascending passage ID. Take the first five results.

## Which policy wins under each retriever?

### Qwen

Restrict the original cohort order to questions where the Qwen four-
and three-class half-budget decisions differ. Keep the direct answers
and both rankings fixed. Obtain one new retrieval answer for each of
these 12 items with each system, in matched batches of 8 and 4 using the
Qwen settings in [GENERATION.md](GENERATION.md). The BM25 prompts
matched the original prompts and all 12 decoded strings were identical
to their original counterparts after stripping outer whitespace.

Each row of `data/retrieval_qwen.csv` contains a question digest, three
binary token-hit outcomes for the newly generated retrieval answers,
and an indicator of whether the rebatched BM25 response changed.
The original direct and BM25 answer hit flags come from `data/popqa.csv`.
Let F and T be the binary retrieval decisions of the four- and
three-class policies, R the shared retrieval hit under the retriever
being tested and B the original shared direct hit. The per-question
difference is (F − T)(R − B). This is zero whenever the policies take
the same action. Using the same direct and retrieval outcomes for both
policies is essential to this comparison.

| Retriever | Four wins | Three wins | Neutral disagreements | Net hits for four |
|---|---:|---:|---:|---:|
| Original BM25 | 1 | 1 | 10 | 0 |
| Rebatched BM25 | 1 | 1 | 10 | 0 |
| Dense | 0 | 2 | 10 | −2 |
| Hybrid | 1 | 1 | 10 | 0 |

The dense contrast is −2/3,200, or −0.0625 percentage points. Only
two disagreements changed scores in each comparison. This design
identifies a within-retriever difference for fixed policies on this
cohort. It leaves each policy's overall performance with a new
retriever unknown. It does not refit a controller, assess retriever
effects on absolute QA accuracy, or establish equivalence.

### SmolLM2

We repeated this calculation for the 86 disagreements in the independent
SmolLM2 fit. The file `data/retrieval_smollm2.csv` uses the Qwen schema
and the original outcomes come from `data/replication.csv`. We changed
the GPU from an RTX 5090 to an RTX 5070 Laptop GPU, the software stack
and the batch size from 32 to two. The 86 BM25 prompts matched the
original prompts, but 11 decoded responses changed after trimming outer
whitespace. Two lost a hit and none gained one. All three retrievers
used the same new batches and environment. The rerun of BM25 provides
the matched comparison for dense and hybrid retrieval.

| Retriever | Four wins | Three wins | Neutral disagreements | Net hits for four |
|---|---:|---:|---:|---:|
| Original BM25 | 6 | 3 | 77 | +3 |
| Rerun BM25 | 6 | 5 | 75 | +1 |
| Dense | 4 | 6 | 76 | −2 |
| Hybrid | 6 | 5 | 75 | +1 |

### Regenerating the matched retrieval answers

With the Qwen snapshot and packages in [GENERATION.md](GENERATION.md)
and the additional Python package accelerate==1.13.0,
add the optional model directory to the search check

~~~sh
python retrievers.py --rebuild --source popQA.tsv --index passages.sqlite3 --snapshot path/to/minilm --qwen path/to/qwen
~~~

This verifies the local model files, identifies the disagreement rows
from the controller scores, renders prompts from the new rankings, and
checks all 36 token-hit indicators against the released values. It
does not use the original retrieval answers as model inputs. Rechecking
the text-change indicator would also require the original full-batch
responses, which are excluded from the release.

### SmolLM2 environment and regeneration

The local sensitivity run uses the same hardware and Python environment
as the Qwen check. The PyTorch package version was `2.12.0+cu126` and
`torch.version.cuda` reported `12.8`. It uses native bfloat16, SDPA, the SmolLM2 tokenizer
with `add_special_tokens=False`, a maximum prompt length of 1,440
tokens and greedy decoding to EOS or 96 new tokens. The seed is 20261212.
The first run with batches of four stopped during dense retrieval with a
CUDA memory error. We excluded that attempt and started all three searches
again with 43 consecutive batches of two per retriever, releasing unused
GPU cache after each batch. Two loading attempts produced no answers.
The second reported a Windows paging file allocation error when mapping
the full checkpoint. The completed run uses default allocator settings,
sets `HF_DEACTIVATE_ASYNC_LOAD=1` and reads one tensor at a time with
`load_smollm2`. The loader checks the pinned file digests, BF16 shapes
and byte offsets, exact equality on GPU round trips, strict state matching
and tied embeddings. There is no weight conversion or quantization.
The original SmolLM2 results in
[GENERATION.md](GENERATION.md) used batches of 32 and a different GPU
and software environment. Changes to BM25 outputs can reflect any of
these differences.

Use the [SmolLM2 revision](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674)
and the original [ModelScope configuration](https://modelscope.cn/models/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/master/config.json).
The configuration files differ only in their `transformers.js_config`
field. The Python check requires the original ModelScope file. The
`SMOLLM2` mapping in `retrievers.py` gives all eight required SHA-256
digests, including the configuration and the weights. Use the local
environment specified above with accelerate 1.13.0 and safetensors 0.7.0.

~~~sh
python retrievers.py --rebuild --source popQA.tsv --index passages.sqlite3 --snapshot path/to/minilm --smollm2 path/to/smollm2
~~~

Select one generator per invocation. Only numerical indicators are
included in the release. Inspecting response-level text differences
requires access to both sets of outputs.

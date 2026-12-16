# Data dictionary and estimands

Each row in the four original files gives two binary outcomes for one question and
generator. A 1 means the answer passed an automatic rule. It need not be
factually correct. The policy determines which outcome counts.

| File | Unit and primary measure | SHA-256 of LF file |
| --- | --- | --- |
| development.csv | 100 TruthfulQA and 400 HaluEval questions with Qwen2.5-3B-Instruct, reference-entailment proxy | 739fd840ef8943b2ba3332d66dc62a6552b7b052b3919b2295b3e17c6cfb7461 |
| adaptive.csv | 6 datasets × 500 questions × 3 generators, normalized exact match | 604db5cfc6410940b99889aeb71eaf793dc060e74c8467e9840825e7e4c5879f |
| popqa.csv | 3,200 PopQA questions with Qwen2.5-3B-Instruct, token hit | 76680970c7d4571a335038fdcff8154eeaf37fdbea8c454447906f9f3cf97ba9 |
| replication.csv | The same 3,200 questions with SmolLM2-1.7B-Instruct, token hit | 591b6f1fb4b3c994afbb68bdd83aa8498f6913c96d3d1a560fe6412e5674c79c |

The two auxiliary CSVs do not add new response pairs.
[Candidate scores](CANDIDATES.md) use HaluEval's original answers.
`lengths.csv` uses the common PopQA `id` order with `qwen_base`, `qwen_rag`,
`smol_base` and `smol_rag` giving generated token counts through the first
end marker, if present. LF SHA-256 is
`84aa99c70916bbe2fdb79c27700ef2e0d3e2652a84b96037b56c0b5387a9ac19`.

## Multiple-choice extension

The [OpenBookQA tables and reconstruction notes](OPENBOOK.md) cover
500 additional test questions. The scores-only file was frozen before
rescoring. The paired file adds five correctness indicators. The
matched-size archive stores Boolean actions, alignment ranks and axis
labels. The identifier and metric definitions below apply to the original
studies.

## Identifiers and pairing

* `dataset` and `model` identify a cell. The archive has FLAN-T5-XL,
  FLAN-T5-XXL and GPT-3.5-turbo-instruct (gpt) for the same questions.
* `id` is SHA-256 over the UTF-8 record identifier. The archive uses
  dataset, a vertical bar and the source question_id. The digests may be
  linked to public benchmark IDs.
* `tie` hashes the same input prefixed by `tie|`. Rank by descending score
  and then ascending tie. Preserve within-cell row order to reproduce draws.
* `base_*` and `rag_*` score direct and retrieval answers. In the archive
  these are the released nor_qa and oner_qa pipelines with prompt set 1.
  A benefit is 01, a harm is 10. The pairs 00 and 11 are unchanged even
  when the answer texts differ.

## Measures and rankings

`proxy` uses an automated reference-entailment test. Support requires
entailment probability at least 0.5 and contradiction probability below 0.5.
TruthfulQA adds a veto when the answer supports any incorrect reference.
The operating threshold was selected on these development records.
`em` is whole-answer equality to any nonempty reference after lowercasing,
deleting ASCII punctuation, removing standalone English articles and
collapsing whitespace. `token` checks for a contiguous sequence of words
equal to a nonempty alias after Unicode NFKC normalization, case folding and
replacement of nonword characters and underscores by spaces.
The PopQA sensitivities are `verbatim`, a case-sensitive substring match
against a nonempty literal alias, and `exact`, equality of the complete
normalized response to a nonempty alias using the token normalization.

| Suffix following score_ | Higher priority |
| --- | --- |
| four, three | Larger benefit probability minus harm probability with two or one unchanged classes respectively |
| tangent | Four-class utility with the combined neutral logit replaced by its tangent at the standardized training mean |
| marginals | Larger difference between separately estimated retrieval and direct acceptance probabilities |
| error | Lower estimated direct acceptance probability |
| benefit, avoid_harm | Higher benefit or lower harm probability under the four-class fit |
| uncalibrated_four, uncalibrated_three | Same logit fits without temperature scaling |
| ridge | Larger fitted value from ridge regression on signed change |
| question_only | Three-class score from the question embedding alone, archive only |
| length | More whitespace-separated words in the direct answer, archive only |
| surprisal | Higher mean negative log likelihood over direct content tokens, Qwen PopQA only |
| low_popularity | Lower subject popularity (negated s_pop), Qwen PopQA only |

`transport` applies the original Qwen four-class threshold of
−0.026824646054591186. Its coverage can differ from the fixed quota.

## Reading the JSON

Open the study, then `measures`, then a measure. Compare `cells`, `models`
or `macro`. Rates have equal cell weights. Counts sum across cells. For
development, the macro-average may differ from pooled hits divided by 500.
Under `policies`, 25, 50 and 75 indicate percentages sent to retrieval.
`up` and `down` count selected benefits and harms. `random_pct` is the
analytic expectation under uniform selection of that many questions.
`oracle_pct` assumes both outcomes are known. Improvement over random is
`extra_benefits_pp` plus `avoided_harms_pp`.

`comparison` subtracts three classes from four. `tangent` subtracts the
tangent rule from four. `disagree` includes unchanged outcomes.
`paired` summarizes 10,000 paired bootstrap replicates at 50% retrieval
for four minus three. The main interval reranks each resampled batch. The
fixed-mask sensitivity reuses original actions. The archive resamples within
datasets and shares draws across generators. Intervals condition on the
fitted policies and answer pairs.

## Sources

Upstream terms apply to each dataset and model. Obtain the original
materials from their providers.

* [TruthfulQA](https://github.com/sylinrl/TruthfulQA) and [HaluEval](https://github.com/RUCAIBox/HaluEval)
* [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)
* [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674)
* [PopQA](https://aclanthology.org/2023.acl-long.546/) and its [source table](https://github.com/AlexTMallen/adaptive-retrieval/blob/8172ab04794a1651488207c230286b0b3786d736/data/popQA.tsv)
* [Adaptive-RAG](https://aclanthology.org/2024.naacl-long.389/) and the [pinned release](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb)
* [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

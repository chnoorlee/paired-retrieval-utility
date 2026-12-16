# OpenBookQA revision experiment

Design recorded before generating any FLAN predictions. Earlier PopQA and archive findings and split overlap counts are known. This is a revision extension, not a registration of the original paper.

Use Ai2 OpenBookQA V1 Sep2018 Main English splits in file order, with all 500 test questions. Drop train stems seen in dev or test and dev stems seen in test, using refit_archive.norm. A second analysis also drops every train and dev row whose Additional.fact1 is in test. Use that field only for this decontamination and clustering. Neither rule controls exposure during pretraining or instruction tuning.

Use the stem as query against the 1,326 Main facts, indexed in file order after stripping surrounding quotes. Use SQLite FTS5 BM25 (retrievers.query_expression), exhaustive CPU MiniLM (refit_archive.make_encoder), and retrievers.fusion at depth 50. Break ties by file index. Use the first five facts or as many as available. Include a test-only context control of five facts sampled without replacement by ordering indices on SHA256 of random|ID|index (zero based).

Use frozen google/flan-t5-base 7bcac572ce56db69c1ea7c8af255c5d7c9672fc2, CUDA BF16 eval, first decoder step, pad start. Restrict to single-token letters A through D, argmax in label order. The optional prefix is "Facts:\n" followed by one fact per line and a blank line. Then "Question: {stem}\nA. {text}\nB. {text}\nC. {text}\nD. {text}\nAnswer with one letter:". Check length <= 512 without truncation. Use direct last decoder hidden states only as inputs. Low maximum probability within the four letters is a confidence comparator.

For each retriever and each training filter refit both heads with refit_stability.fit, training-only scaling, C=0.001, per-head temperature on dev. Select exactly 250 questions by descending score and SHA256 of tie|ID ascending. Freeze the fitted scores and their digest before scoring with the official test keys. Use exact option correctness.

Primary contrast here is the difference in correct counts for four minus three on BM25 with the stem filter. Report both other retrievers and both filters without selection. Also evaluate fixed BM25 allocations on the other retrievers. Give direct, always, uniform expectation and low-confidence results. Report exchanged questions, wins and losses. Use 10,000 paired question bootstrap draws with reranking at 250 per draw and stable copies. Report percentile 2.5 and 97.5 limits. Additionally resample whole supporting-fact groups with fixed original decisions, reporting the difference per question for variable sample sizes. All intervals condition on fitted scores. Keep raw questions, keys, generations and features local.

## Hardware amendment before prediction

The CUDA path ran out of memory during initialization or the first forward pass and produced no predictions. Run all arms on CPU BF16 with eager attention, 12 threads, length-sorted batches of eight per arm (stable sort by token count). Restore original order for fitting and evaluation. Where BM25 returns no facts the prompt is identical to direct, so reuse the direct prediction for that attempt. The quota counts attempts. The ranks are frozen at SHA-256 8243760ea3ae5175331f618768967ac52b9a2c5c2f49b6731537bdc9463d274c. No labels, prompts, quotas, contrasts or data filters change.

## Implementation correction after the first evaluation

Do not use the scores from df5fc74. In that run direct answers on the
500 test items comprised 59 B and 441 C choices. After inspecting the
aggregate evaluation (direct 126, both BM25 policies 121), we traced
this to calling tie_weights() unconditionally after loading a checkpoint
whose output projection and input embeddings differ. This replaced the
trained output projection. The initial results do not evaluate FLAN-T5-base.

We retain the original record in Git history. For the corrected run, keep
the distinct projection, verify the assigned tensors and decoder scaling,
regenerate every arm from scratch and refit both heads. Keep the same
data, ranks, prompts, defaults, contrasts and uncertainty analyses. Freeze
the corrected scores again before evaluating the corrected predictions.
The answer key has already been used in the invalid run. The rerun uses
the same test questions and is not an independent blind evaluation.

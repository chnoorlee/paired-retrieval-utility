# Paired retrieval utility

When should a question answering system replace a direct answer with a
retrieval-augmented answer? This repository studies whether a controller
benefits from distinguishing two ways the measured outcome can stay the
same. The four-class and three-class comparison matches questions,
retrieval counts and available inputs.

## Analysis plans

- [Transfer to PopQA](plans/popqa.md) uses a fixed generator and previously
  fitted four-state controller. The endpoint is a paired difference in
  alias hits at 50% retrieval.
- [Analysis of published Adaptive-RAG answers](plans/adaptive.md) uses
  newly fitted controllers and archived predictions from three generators.
  It evaluates normalized exact match on six datasets.
- [Cross-family replication](plans/replication.md) repeats the PopQA
  comparison with a separate SmolLM2 fit. The plan is a local record
  published here after generation, before external scoring.

The plans were drafted locally. Their relative file references describe the
research workspace. The first public commit was made during PopQA generation,
after the Qwen development comparisons and archive feature extraction, before
opening the new evaluation scores. It is a version record, not a prospective
registration. Development results were known when designing the studies.

## Fixed answer key

The [OpenBookQA experiment](OPENBOOK.md) refits both controllers with
three retrievers under two training filters. The [protocol](plans/openbook.md)
and CPU amendment preceded prediction. We invalidated the first run
after discovering an overwritten output projection and reran all arms.
The corrected BM25 policies each scored 254/500. A [post hoc size
control](plans/size.md) checks whether random deletion of training and
calibration questions can also shift the number of correct answers.

## Follow-up analyses

The original evaluation results were known before these exploratory checks.

- [Equal parameter counts](LATENT.md) compare supervised, tied and latent
  four-logit models with the ordinary three-class fit at unit temperature.
- [Paired refits](STABILITY.md) vary training and calibration questions in
  400 paired draws with five generators. The central ranges of the joint
  resampling differences span zero in all three studies.
- [Caps, label choice, simulation and masked assessments](EXTENSIONS.md)
  compare fixed and optional spending. Leaving some searches unused helped
  in the archive. The positive-score rule still spent the full half budget
  for SmolLM2 and scored below keeping every draft.
- [Stopping after refitting](STOP_REFITS.md) compares using only positive
  scores with filling the half quota on the same 400 draws. The mean
  change was positive in the archive and negative for Qwen on PopQA.
  SmolLM2 rarely left capacity unused. The plotting script reproduces
  the archive and Qwen scatter plots.
- [Retrieval sensitivity](RETRIEVERS.md) measures top-five alias presence
  on 3,200 PopQA questions for BM25, dense search and rank fusion.
  Regenerating the retrieval answers on 12 Qwen and 86 SmolLM2 disagreements
  identifies differences between fixed policies for each retriever.
  Estimating absolute hit rates would require answers on shared actions.

Numerical replay starts from released records. Rebuilding fits, regenerating
answers or reconstructing the index needs additional inputs and dependencies.
The masked reference assessments were automated and share a model.

## Replay

The [data dictionary](DATA.md) describes the CSVs, upstream sources,
metrics and JSON fields. Use Python 3.11+ and NumPy 1.22+ from this
directory. The reference replay used Python 3.14.3 and NumPy 2.4.4.
Choose new output paths. Omitting the study option replays all recognized
CSVs in the data directory.

```sh
python -B -m unittest
python -B latent.py
python -B openbook.py
python -B openbook_size.py
python -B historical.py --output historical.json
python -B replay.py --output results.json
python -B supplement.py candidates
python -B supplement.py lengths --output lengths.json
python -B transfer_diagnostics.py --output intervals.json
```

The original four analysis files contain 15,900 pairs. The following comparisons
use 50% retrieval. The intervals use paired resampling with reranking,
in percentage points for the four-class policy minus the three-class policy.

| Analysis | Pairs | Four hits | Three hits | 95% interval |
|---|---:|---:|---:|---:|
| Qwen development, proxy | 500 | 184 | 184 | Development only |
| Qwen PopQA, token | 3,200 | 472 | 472 | [−0.0625, 0.1250] |
| SmolLM2 PopQA, token | 3,200 | 548 | 545 | [−0.1563, 0.2500] |
| Adaptive-RAG, exact | 9,000 | 2,754 | 2,757 | [−0.2444, 0.2000] |

Both PopQA rows share 3,200 questions, while the archive has 3,000
questions shared by three generators. Quotas are per dataset and model.
See the [PopQA results](RESULTS.md), [generation details](GENERATION.md)
and [cohort reconstruction](COHORT.md). The PopQA diagnostic intervals for
other controls and the gain decomposition were added after the main results.

The [historical threshold analysis](HISTORICAL.md) reproduces selection
and stratified intervals from the development CSV. These intervals hold
the selected decisions fixed on the very data used to choose them.
The [source-answer diagnostic](CANDIDATES.md) evaluates the scoring
model on HaluEval's original correct and incorrect answer candidates.

To rebuild the archive analysis from upstream material, follow the
[offline refit instructions](REFIT.md). They cover text encoding, label
calculation, controller fitting and comparison with the CSV. This route
uses additional dependencies and requires the pinned source archives.

The [exploratory diagnostics](DIAGNOSTICS.md) extend the archive comparison
to other baselines and include commands to reproduce both figures.
The [decision comparison](SWITCHES.md) traces which disagreements between
the fitted classifiers persist after replacing the combined neutral
logit with its tangent.
The [tied model](TIED.md) examines what changes when both neutral labels
receive equal weight on each unchanged pair. This additional refit uses
Python 3.11+ and the same upstream inputs as the archive reconstruction.

## Scope

The measures concern benchmark responses and do not establish factual
correctness. The archived comparison concerns the two released answer
pipelines, including their prompts. No human rating or endorsement is implied.
The initial commit contains the analysis plans only. Reproduction of the
two PopQA comparisons starts from exported scores and decisions. The
separate archive refit starts from upstream answers.

Third-party texts, model weights and benchmark answer keys remain with their
respective providers. See the plans for pinned upstream sources.

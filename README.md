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

## Replay

The [data dictionary](DATA.md) describes the CSVs, upstream sources,
metrics and JSON fields. Use Python 3.10+ and NumPy 1.22+ from this
directory. The reference replay used Python 3.14.3 and NumPy 2.4.4.
Choose new output paths. Omitting the study option replays all recognized
CSVs in the data directory.

```sh
python -B -m unittest
python -B historical.py --output historical.json
python -B replay.py --study development --output development.json
python -B replay.py --study adaptive --output adaptive.json
```

The two released files contain 500 development pairs and 9,000 archive
pairs. The latter come from 3,000 questions. As a quick check, in
`adaptive.json` under adaptive / measures / em / macro, the calibrated
four-class and three-class policies at 50% give 2,754 and 2,757 hits.
The paired interval spans zero. The release omits incomplete experiments.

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
This repository is an evolving research artifact. The initial commit contains
the analysis plans only.

Third-party texts, model weights and benchmark answer keys remain with their
respective providers. See the plans for pinned upstream sources.

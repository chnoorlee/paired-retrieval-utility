# Paired retrieval utility

When should a question answering system replace a direct answer with a
retrieval-augmented answer? This repository studies whether a controller
benefits from distinguishing two ways the measured outcome can stay the
same. The question, budget and available inputs are matched across controllers.

## Analysis plans

- [Transfer to PopQA](plans/popqa.md) uses a fixed generator and previously
  fitted four-state controller. The endpoint is a paired difference in
  alias hits at 50% retrieval.
- [Analysis of published Adaptive-RAG answers](plans/adaptive.md) uses
  newly fitted controllers and archived predictions from three generators.
  It evaluates normalized exact match on six datasets.

The plans were drafted locally. Their relative file references describe the
research workspace. The first public commit was made during PopQA generation,
after the Qwen development comparisons and archive feature extraction, before
opening the new evaluation scores. It is a version record, not a prospective
registration. Development results were known when designing the studies.

## Scope

The measures concern benchmark responses and do not establish factual
correctness. The archived comparison concerns the two released answer
pipelines, including their prompts. No human rating or endorsement is implied.
This repository is an evolving research artifact. The initial commit contains
the analysis plans only.

Third-party texts, model weights and benchmark answer keys remain with their
respective providers. See the plans for pinned upstream sources.

# 09: CI Quality Gate and Evaluation Artifacts

**What to build:** Run the deterministic retrieval evaluator in CI and preserve its metric artifact for every change affecting embeddings, adapters, indexing, or search.

**Blocked by:** 07: Retrieval Evaluation Vertical Slice; 08: Collection Adapter Baseline Comparison

**Status:** implemented

- [x] Add a CI command for the fast fixture evaluator
- [x] Publish the JSON metrics artifact on every run
- [x] Define protected thresholds for image Recall@1, text Recall@1, filter correctness, and test pass rate
- [x] Fail CI on metric regression beyond configured tolerance
- [x] Keep the smoke dataset and expected results in source control
- [x] Separate fast fixture gates from larger private benchmark jobs
- [x] Include model, adapter, dataset, and git identifiers in the artifact

**Acceptance criteria:** A deliberately failing fixture or threshold causes CI failure, while a passing run publishes a readable metrics artifact.

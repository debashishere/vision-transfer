# 07: Retrieval Evaluation Vertical Slice

**What to build:** A deterministic offline retrieval evaluator that accepts a versioned manifest of labeled image and text queries, runs the same search path as production, and emits a JSON artifact with ranked metrics and filter checks. This creates a reliable smoke gate for retrieval quality before shipping embedding or search changes.

**Blocked by:** 03: Two-Tier Item Ingestion; 04: Dual-Modal Search with Group Rollup & Metadata Filtering

**Status:** completed

- [x] A versioned query manifest supports text and image queries with relevant item IDs, group IDs, metadata filters, modality, and expected outcomes
- [x] The evaluator runs the same embedding and collection-search flow used by the service, not a parallel or simplified implementation
- [x] Metrics include Recall@1, Recall@5, Recall@10, MRR, group Recall@K, and filter correctness
- [x] A JSON artifact records dataset version, model version, git commit, collection ID, and the computed metrics
- [x] Blue, red, and green fixture queries rank the expected match first and remain deterministic across two runs
- [x] The fixture suite is explicitly documented as a smoke gate, not a production benchmark

**Acceptance criteria:**
- [x] `python -m pytest` covers the evaluator behavior
- [x] A local command produces a JSON metrics artifact
- [x] Image and text baseline results are reproducible across two evaluation runs
- [x] The query fixture set is source-controlled and used as a regression guard

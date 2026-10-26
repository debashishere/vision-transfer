# 11: Representative Retrieval Benchmark Dataset

**What to build:** Create a larger labeled evaluation dataset suitable for retrieval-quality claims beyond the checked-in smoke fixtures.

**Blocked by:** 07: Retrieval Evaluation Vertical Slice; 09: CI Quality Gate and Evaluation Artifacts

**Status:** completed

- [x] Define dataset ownership, versioning, and access controls
- [x] Include image queries, text queries, relevant items, relevant groups, and graded relevance where available
- [x] Split by group and time to prevent product-variant leakage
- [x] Add hard negatives and metadata-filter cases
- [x] Track annotation provenance and disagreement
- [x] Run the evaluator against the benchmark without exposing private data in CI logs
- [x] Schedule benchmark runs and compare model/adapter versions over time

**Acceptance criteria:** A versioned benchmark produces stable image/text/group-level metrics and can be rerun without changing the test labels or leaking private assets.

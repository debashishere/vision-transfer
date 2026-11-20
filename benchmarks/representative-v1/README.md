# Representative Retrieval Benchmark Dataset (`representative-catalog-2026-01`)

This directory contains a versioned, multi-category retrieval benchmark dataset (`schema_version: benchmark-v1`) designed for evaluating image, text, and group-level retrieval quality beyond the 3-item CI smoke gate (`ci/fixtures/`).

## Ownership, Versioning, and Access Controls

- **Owner:** `search-quality-team`
- **Dataset Version:** `representative-catalog-2026-01`
- **Classification:** `public` (`ci_safe: true`, `pii_present: false`)
- **Governance Rules:**
  - `owner` and `access` metadata are validated on load and stripped from evaluator outputs.
  - Private/restricted benchmarks (`ci_safe: false` or `classification` in `restricted`/`confidential`) are automatically sanitized in CI-safe mode so raw query text, filesystem/S3 paths, metadata, and per-query asset IDs are never exposed in CI logs or public artifacts.
  - `test` split labels are hashed into `labels_digest` (SHA-256) and verified across repeated benchmark history runs so test labels cannot silently drift between runs.

## Split Policy & Leakage Prevention

- **Group Isolation:** Every `group_id` appears in strictly one split (`train` or `test`). Product variants (`*_v1`, `*_v2`) never span across `train` and `test`.
- **Temporal Ordering:** All `train` items were captured between `2026-01-02` and `2026-01-14`; all `test` items were captured between `2026-02-01` and `2026-02-18`, with queries captured `2026-02-19`.

## Dataset Composition

- **Items:** 24 items across 12 product groups (8 train items / 4 groups; 16 test items / 8 groups) spanning `footwear`, `bags`, and `home`.
- **Queries:** 20 queries total (4 train, 16 test: 6 image queries and 10 text queries), including:
  - Multi-variant group rollup (`group_by: true`, `relevant_groups`)
  - Graded relevance (`0..3` for `ndcg_at_5` / `ndcg_at_10`)
  - Hard negative items (`hard_negative_items`)
  - Metadata filters (`$eq`, `$lte`, `$gte`, `$in`, and negative empty-result filter checks)
- **Annotation Provenance:** Dual-annotator review with senior adjudication (`annotator_count: 3`, `disagreement_rate: 0.1`, per-query adjudication flags).

## Running and Comparing Versions Over Time

Run the benchmark and record a longitudinal history entry without exposing sensitive details in CI logs:

```bash
./venv/bin/python -m service.benchmark \
  --benchmark benchmarks/representative-v1/benchmark.json \
  --split test \
  --ci-safe \
  --history-file artifacts/benchmark-history.jsonl \
  --output artifacts/benchmark-run.json
```

Compare model/adapter versions recorded in history:

```bash
./venv/bin/python -m service.benchmark \
  --compare-history artifacts/benchmark-history.jsonl \
  --output artifacts/benchmark-comparison.json
```

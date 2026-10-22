# Training and Evaluation Harness

## Shared Understanding

The first harness is primarily a retrieval-quality harness. API and persistence checks remain important regression tests, but they are not the quality signal for model changes.

| Decision | First implementation |
|---|---|
| Harness scope | Offline image/text retrieval quality with API regression coverage |
| Dataset | Small checked-in deterministic fixtures for local and CI runs |
| Training target | Per-collection projection adapters; base CLIP remains frozen |
| Execution | Local development and CI |
| Observability | Prometheus-compatible metrics and structured JSON logs |

## What the Harness Must Prove

For every model or adapter change, the harness should answer:

1. Did retrieval quality improve against the collection's labeled queries?
2. Did image and text retrieval both remain valid?
3. Did group rollup and metadata filtering remain correct?
4. Did the adapter improve the target collection without changing the base model?
5. Did latency and failure rates remain within the defined budget?

## Dataset Contract

The checked-in fixtures (`ci/fixtures/smoke-manifest.json` and `ci/fixtures/images/{blue,red,green}.png`) are a deterministic **smoke gate**, not a production retrieval-quality benchmark. They are useful for testing wiring, ranking order, filtering, persistence, and repeatability, and they are not sufficient to claim production retrieval quality.

Run the offline retrieval evaluator locally to emit a JSON metrics artifact:

```bash
./venv/bin/python -m service.evaluator \
  --manifest ci/fixtures/smoke-manifest.json \
  --output artifacts/smoke-evaluation.json
```

Each evaluation query should contain:

```json
{
  "query_id": "q_blue_001",
  "modality": "text",
  "query": "blue footwear",
  "relevant_items": ["blue_fixture_001"],
  "relevant_groups": ["blue_product"],
  "filter": {
    "category": "footwear"
  }
}
```

The first real benchmark should be split by `group_id`, not by image file. Product variants from the same group must not appear in both training and test sets.

## Representative Benchmark Dataset & Longitudinal Tracking

Beyond `ci/fixtures/`, `benchmarks/representative-v1/benchmark.json` provides a versioned `benchmark-v1` dataset (`representative-catalog-2026-01`) with:

- Dataset ownership (`owner`), `dataset_version`, and `access` controls (`classification`, `ci_safe`, `allowed_roles`, `redacted_fields`)
- Annotation provenance, `annotator_count`, and `disagreement_rate` (dataset-level and per-query)
- Group- and time-disjoint `train` / `test` splits preventing product-variant leakage
- Image and text queries, multi-variant `relevant_items`, `relevant_groups`, `graded_relevance`, `hard_negative_items`, and metadata filters (`$eq`, `$lte`, `$gte`, `$in`, empty-result checks)
- CI-safe redaction (`--ci-safe` / automatic redaction when `ci_safe=false`) so private asset paths, query strings, owners, and per-query IDs never appear in CI logs or public artifacts
- Immutable `labels_digest` verification and longitudinal model/adapter version comparison via `.github/workflows/benchmark-schedule.yml` and `python -m service.benchmark`

## Baseline and Adapter Runs

Every evaluation run should compare:

```text
base CLIP + no adapter
base CLIP + collection adapter
```

The run record should include:

```text
git_commit
model_version
adapter_version
dataset_version
collection_id
training_config
metrics
```

Adapter promotion requires improvement on the target collection, no critical regression on the shared regression set, correct filtering/grouping, and acceptable p95 latency.

## Initial Metrics

Report these separately for image and text queries:

- Recall@1, Recall@5, and Recall@10
- MRR
- nDCG@K when graded relevance is available
- Group-level Recall@K
- Filter correctness
- Empty-result correctness
- p50, p95, and p99 search latency

The three-image smoke set should assert deterministic expectations such as `blue_fixture_001` ranking first for the blue image and blue text query. It should not use a fixed similarity threshold as a model-quality claim.

## Test Layers

### Unit and regression tests

Use pytest for vector normalization, filtering, grouping, adapter isolation, snapshot recovery, invalid inputs, and model-output compatibility.

### Retrieval evaluation

Run a labeled query manifest through the same embedding and search path used by the service. Store metric results as JSON artifacts and fail CI when a protected metric regresses beyond its tolerance.

### API integration

Create a collection, ingest fixtures, search by image and text, sample uncertainty, train an adapter, restart the service, and verify persistence.

### Later load tests

Use Locust or k6 after the quality harness is stable. Measure concurrent search, ingestion, training, restart recovery, and collection sizes of 10k, 50k, and 100k items.

## Initial Observability

Emit structured JSON events for:

```text
collection_created
items_ingested
ingestion_item_failed
search_completed
active_learning_sampled
adapter_training_started
adapter_training_completed
adapter_training_failed
snapshot_written
```

Each event should include `request_id` where applicable, `collection_id`, `query_modality`, `model_version`, `adapter_version`, duration, result count, and error details without raw image content.

Expose Prometheus-compatible metrics for request count, error count, embedding latency, FAISS latency, ingestion failures, training duration, item counts, and model load duration.

## Next Build Order

1. Add a query-manifest format and deterministic retrieval evaluator.
2. Establish base-model metrics on the checked-in fixtures.
3. Add adapter training to the evaluator and compare before/after metrics.
4. Add CI regression thresholds and JSON metric artifacts.
5. Add structured logs and Prometheus metrics to the service.
6. Add a larger private benchmark split by group and time.
7. Add scheduled benchmarks, tracing, drift monitoring, and experiment tracking.

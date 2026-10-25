# 10: Structured Service Observability

**What to build:** Add structured JSON events and Prometheus-compatible metrics for ingestion, search, persistence, model loading, and adapter training.

**Blocked by:** 03: Two-Tier Item Ingestion; 05: Active Learning Loop; 09: CI Quality Gate and Evaluation Artifacts

**Status:** done (TDD)

## Test-first scope

This issue is intentionally scoped to the public seams that matter to callers and operators, not to internal helper functions. The tests should validate behavior through the collection manager, engine, and REST/MCP interfaces without reaching into private implementation details.

### Seams under test

- Ingestion seam: collection creation and item ingestion via the public collection manager / ingestion API
- Search seam: dual-modal search through the engine and REST endpoint
- Persistence seam: snapshot and index writes for collection and item durability
- Training seam: uncertainty sampling and adapter training pipeline completion/failure
- Readiness seam: model and adapter readiness exposed via metrics and lifecycle signals

### Failing tests to write first

- [x] `test_collection_creation_emits_structured_event_with_required_fields`
- [x] `test_ingestion_success_and_failure_emit_parseable_json_events`
- [x] `test_search_completion_emits_event_with_request_id_collection_id_and_modality`
- [x] `test_metrics_registry_exposes_expected_counter_histogram_and_gauge_names`
- [x] `test_observability_redacts_raw_images_and_sensitive_metadata`
- [x] `test_training_failure_emits_error_type_and_duration_metrics`
- [x] `test_model_readiness_gauge_changes_on_load_and_failure`

These should fail before any implementation work. Each test should assert only on public outputs: emitted JSON events, registry contents, and exposed metric values, not on mocked internals or private helper calls.

## Red → green implementation plan

### 1) Event contract tests (red)

Write the minimal failing tests at the ingestion and search seams. They should verify that each emitted event includes:

- `timestamp`
- `event_name`
- `request_id`
- `collection_id`
- `query_modality` or equivalent mode field
- `model_version`
- `adapter_version`
- `duration_ms`
- `result_count` for search and indexing outcomes
- `error_type` when a failure occurs

The event payload must be valid JSON and must not include raw image bytes or secrets.

### 2) Metric registry tests (red)

Add one deterministic test for the public metrics surface to prove the names and label expectations before wiring the implementation. This should cover:

- counters: request count, failed requests, ingestion failures, training failures
- histograms: embedding latency, FAISS latency, request latency, training duration
- gauges: collection item count, model readiness, adapter readiness

The assertion should verify metric names and required labels, not internal helper invocation order.

### 3) Minimal implementation (green)

Implement the first observable success path only:

- event emission for collection creation + successful ingestion
- metrics registration for the core counters and histograms
- sanitized log output excluding raw images and sensitive metadata

Then expand to failure paths and training/search lifecycle events, keeping each step to a single seam at a time.

### 4) Refactor and hardening (review phase)

After the tests pass, refactor the logging and metric helpers to centralize event formatting and metric registration without changing the external API contract. This is not part of the red-green loop and should be reviewed separately.

## Execution checklist

- [x] Write failing tests for ingestion event contract
- [x] Write failing tests for search event contract
- [x] Write failing tests for metric names and labels
- [x] Implement JSON event formatter with safe redaction
- [x] Implement Prometheus-compatible counters, histograms, and gauges
- [x] Add model and adapter readiness tracking
- [x] Add failure/error typing for ingestion, search, persistence, and training events
- [x] Validate logs and metrics are parseable without changing endpoint behavior

## Acceptance criteria

A local ingestion or search run emits parseable JSON events and Prometheus-compatible metrics without changing endpoint behavior. The emitted data contains the required request metadata and excludes raw images and sensitive metadata, and the metric registry exposes the expected counters, histograms, and gauges.

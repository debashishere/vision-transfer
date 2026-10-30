# 04: Vision Enricher Seam and Best-Effort Ingestion Metadata Enrichment

**What to build:** An optional `Vision Enricher` plugin seam in `Model Registry` that collections can bind at creation time to automatically extract structured `Item Metadata` (tags, captions, OCR text) during ingestion. Enrichment runs best-effort on both JSON URL/path ingestion and multipart uploads without overwriting caller-supplied metadata keys or blocking vector indexing when an enricher fails or times out.

**Blocked by:** 02: Per-Collection Embedding Binding, Persistence, and Dimension-Safe Search

**Status:** ready-for-agent

- [ ] Defines the `Vision Enricher` plugin interface and supports registering/listing enrichers in `Model Registry` and `GET /models`
- [ ] `POST /collections` accepts an optional `vision_enricher_id`, persists it in `Collection Store`, and validates that the identifier is registered
- [ ] Both JSON (`POST /collections/{id}/items`) and multipart (`POST /collections/{id}/items/upload`) ingestion invoke the collection's bound `Vision Enricher` when configured
- [ ] Extracted enrichment fields merge into `Item Metadata` without overwriting keys explicitly provided by the caller
- [ ] Enricher exceptions or timeouts log structured warning events and surface non-fatal warnings without failing item vector indexing
- [ ] End-to-end tests verify metadata merging, caller-key precedence, and fault-tolerant ingestion when an enricher fails or times out

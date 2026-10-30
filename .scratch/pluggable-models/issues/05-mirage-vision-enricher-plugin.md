# 05: Mirage (22 MB Edge VLM) Vision Enricher Plugin

**What to build:** A concrete `Vision Enricher` plugin integrating Cactus Compute's 22 MB Mirage edge vision-language model behind an optional runtime check. When enabled on a collection, uploaded vendor product images are enriched in a single pass with normalized object labels, OCR text, and scene descriptions stored in `Item Metadata` for metadata-filtered search.

**Blocked by:** 04: Vision Enricher Seam and Best-Effort Ingestion Metadata Enrichment

**Status:** ready-for-agent

- [ ] Implements a Mirage `Vision Enricher` adapter that maps single-pass perception outputs (detected objects, OCR text, scene description) into a consistent `Item Metadata` structure
- [ ] Isolates optional Mirage runtime dependencies so the core service boots and runs cleanly when Mirage weights or runtime packages are not installed
- [ ] Surfaces runtime availability status for Mirage in `GET /models` and rejects binding an unavailable runtime cleanly at collection creation or via clear diagnostics
- [ ] Ingested items enriched by the Mirage plugin can be filtered and retrieved using metadata filters on search endpoints
- [ ] Unit and integration tests verify output normalization, unavailable-runtime handling, and end-to-end metadata-filtered search with a test/mocked Mirage runtime

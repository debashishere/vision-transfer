# 04: Dual-Modal Search with Group Rollup & Metadata Filtering

**What to build:** Comprehensive search endpoint (`POST /collections/{id}/search`) enabling dual-modal discovery: querying with an uploaded inspiration image OR a natural language descriptive text prompt. Supports optional dynamic deduplication by group identifier (`group_by=true`) to return unique parent entities (products, brands, or artists) and attribute filtering over item metadata.

**Blocked by:** 03: Two-Tier Item Ingestion (Binary Upload & Remote URL Batch)

**Status:** completed

- [x] `POST /collections/{id}/search` accepts either an image file or a natural language text query (`query_text`)
- [x] Visual queries embed via the image encoder; text queries embed via the text encoder into the shared 512-dimensional vector space
- [x] FAISS index search retrieves nearest neighbors ranked by similarity score
- [x] When `group_by=true`, results over-fetch and deduplicate by `group_id` so that multiple images under the same parent product or artist collapse into a single top match
- [x] Supports JSON metadata attribute filtering (e.g. category matching, price thresholds, status checks) to filter retrieved items
- [x] Returns structured response with item details, similarity scores, resolved group identifiers, and metadata
- [x] Edge cases handled gracefully: querying an empty collection returns 200 OK with an empty array rather than failing
- [x] Tests verify image search, natural language search, group deduplication, and metadata filtering accuracy

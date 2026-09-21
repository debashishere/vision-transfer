# 03: Two-Tier Item Ingestion (Binary Upload & Remote URL Batch)

**What to build:** Ingestion pipeline supporting both direct multipart image uploads and bulk JSON batches with remote image URLs. Items are ingested with unique item identifiers, optional group identifiers (for parent products, brands, or artists), and arbitrary JSON metadata. Embeddings are added to the collection's FAISS index and records are saved in SQLite with automatic index snapshot flush.

**Blocked by:** 02: Collection Namespaces & Embedded Snapshot Durability

**Status:** ready-for-agent

- [ ] JSON batch ingestion endpoint (`POST /collections/{id}/items`) accepts lists of items containing `item_id`, optional `group_id`, `image_url`, and `metadata`
- [ ] Multipart binary upload endpoint (`POST /collections/{id}/items/upload`) accepts binary image files with corresponding item identifiers and metadata
- [ ] Remote image URLs are fetched concurrently via an async HTTP client with timeout handling and error resilience
- [ ] Batches of images are embedded in vector batches to maximize hardware acceleration throughput
- [ ] Indexed vectors are added to FAISS and parallel records are stored in the collection's SQLite table
- [ ] Uploaded temporary files are aggressively cleaned up immediately after embedding, leaving zero orphaned files on disk
- [ ] Tests verify that both upload and remote URL ingestion increment the collection index and populate metadata accurately

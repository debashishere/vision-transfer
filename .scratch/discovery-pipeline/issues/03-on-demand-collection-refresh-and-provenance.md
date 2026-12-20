# 03: On-Demand Collection Refresh & Discovery Provenance

**GitHub Issue:** #20

**What to build:** Enables users and callers to refresh any curated `Collection` on demand via `POST /collections/{collection_id}/refresh` so it re-queries the `Image Search Provider` using its persisted discovery configuration, rebuilds and re-ranks its items cleanly, and updates refresh timestamps and provenance metadata.

**Blocked by:** #19: Multi-Signal Candidate Ranking, Near-Duplicate Suppression & Top-N Enrichment

**Status:** ready-for-agent

- [ ] Exposes `POST /collections/{collection_id}/refresh` accepting optional overrides (such as updated `top_n` or candidate limit) while defaulting to the `Collection`'s stored `discovery_query`
- [ ] Rebuilds and re-ranks the curated `Collection` cleanly on refresh so stale or lower-ranked items from prior runs do not accumulate, and updates `last_refreshed_at` in persisted provenance
- [ ] Surfaces saved discovery provenance (`discovery_query`, `top_n`, `last_refreshed_at`) in `GET /collections/{collection_id}` metadata
- [ ] Returns explicit `404` when the collection does not exist and `400` when the collection was not created via discovery (and no query override is supplied)
- [ ] Integration tests verify end-to-end refresh re-ranking, provenance timestamp updates, searchability after rebuild, and error cases

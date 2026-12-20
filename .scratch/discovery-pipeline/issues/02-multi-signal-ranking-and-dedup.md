# 02: Multi-Signal Candidate Ranking, Near-Duplicate Suppression & Top-N Enrichment

**GitHub Issue:** #19

**What to build:** Upgrades the `Discovery Pipeline` from raw search order to curated selection so only the highest-quality, most relevant, and visually diverse images enter the `Collection`. Candidates are filtered by dimension and image validity gates, scored and ranked using text-image relevance (when supported), search rank, and resolution/aspect quality, deduplicated via embedding similarity, and enriched with an optional `Vision Enricher` only after top-$N$ selection.

**Blocked by:** #18: Phrase-to-Collection Discovery Tracer Bullet & Pluggable Image Search Providers

**Status:** ready-for-agent

- [ ] Rejects broken fetches, non-image payloads, and low-resolution or extreme-aspect-ratio thumbnails before ranking
- [ ] Computes a composite `discovery_score` combining text-to-image cosine similarity (when `supports_text` is true), search-result rank prior, and resolution/aspect quality, falling back cleanly when an `Embedding Provider` is image-only (`supports_text` is false)
- [ ] Suppresses near-duplicate candidates whose image embedding cosine similarity to a higher-ranked selected item exceeds a configurable threshold
- [ ] Runs the collection's optional `Vision Enricher` best-effort only on the surviving top-$N$ items rather than rejected candidates
- [ ] Persists `discovery_rank` and `discovery_score` in each item's `Item Metadata` and returns items ordered by rank in discovery responses
- [ ] Unit and API integration tests verify quality filtering, dual-modal vs image-only ranking fallback, near-duplicate suppression, and post-selection enrichment

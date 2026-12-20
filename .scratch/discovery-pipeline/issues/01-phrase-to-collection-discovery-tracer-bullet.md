# 01: Phrase-to-Collection Discovery Tracer Bullet & Pluggable Image Search Providers

**GitHub Issue:** #18

**What to build:** A thin end-to-end `Discovery Pipeline` path allowing callers to submit a product name or search phrase to `POST /collections/discover` and receive a newly populated `Collection` of fetched, embedded images. Searching goes through a pluggable `Image Search Provider` abstraction supporting Google-backed APIs (Serper and Google Custom Search JSON API via environment configuration) plus an offline test double, with deterministic `collection_id` slugification, collision handling, and provenance persistence.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Defines a pluggable `Image Search Provider` contract with environment-configured Serper and Google Custom Search JSON API implementations alongside a deterministic offline test double
- [ ] Exposes `POST /collections/discover` accepting a search phrase, optional `collection_id`, optional `embedding_model_id` and `vision_enricher_id`, `top_n`, and `if_exists` (`error`, `replace`, or `merge`)
- [ ] Auto-slugifies `collection_id` from the search phrase when omitted and returns `409 Conflict` if the target `Collection` already exists with `if_exists="error"`
- [ ] Concurrently fetches candidate images, embeds them with the `Collection`'s bound `Embedding Provider`, stores query provenance (`discovery_query`, `source_url`, `source_domain`) in `Item Metadata`, and records discovery config in the `Collection` store
- [ ] End-to-end API tests verify discovery collection creation, collision handling, `replace`/`merge` modes, and searchability of discovered items without live network calls

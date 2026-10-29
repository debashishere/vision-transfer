# 02: Per-Collection Embedding Binding, Persistence, and Dimension-Safe Search

**What to build:** Per-`Collection` `Embedding Provider` selection so callers can pick an embedding model when creating a collection (defaulting to the service default), persist that binding across restarts, and automatically size the collection's FAISS `Vector Index` and `Domain Adapter` to the provider's dimension. Legacy collections on disk without recorded model metadata continue working seamlessly, and populated collections reject attempts to change their bound embedding model.

**Blocked by:** 01: Model Registry, Default CLIP Provider, and Model Catalog Endpoint

**Status:** ready-for-agent

- [ ] `POST /collections` accepts an optional `embedding_model_id` (defaulting to `openai/clip-vit-base-patch32`) and rejects unknown or unregistered model identifiers with `400`
- [ ] `Collection Store` persists `embedding_model_id` and `dimension` on disk and restores them on startup
- [ ] Legacy collections on disk lacking recorded model config default cleanly to `openai/clip-vit-base-patch32` (`512`-d)
- [ ] `GET /collections` includes each collection's bound `embedding_model_id` and `dimension`
- [ ] Ingestion, search, and `Domain Adapter` initialization/fine-tuning resolve the collection's bound provider and operate natively at any registered embedding dimension
- [ ] Attempting to change a collection's `embedding_model_id` once items are indexed is rejected with `409 Conflict`
- [ ] Integration tests verify multi-dimension collections (e.g., `384`-d and `512`-d) across ingestion, search, adapter training, and service restart

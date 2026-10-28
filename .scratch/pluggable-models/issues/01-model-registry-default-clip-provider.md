# 01: Model Registry, Default CLIP Provider, and Model Catalog Endpoint

**What to build:** A lazy-loaded, memory-bounded `Model Registry` and `Embedding Provider` contract that wraps the existing `openai/clip-vit-base-patch32` backbone as the default registered provider while keeping all existing inference, search, and adapter callers working seamlessly. Users and agents can query a new `GET /models` endpoint to inspect available models, their embedding dimensions, and their supported modalities.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Defines the `Embedding Provider` interface covering model identifier, embedding dimension, `supports_text` capability flag, image embedding, and optional text embedding
- [ ] Implements a `Model Registry` with lazy loading on first use, configurable in-memory eviction cap, explicit Python plugin registration hooks, and `trust_remote_code=False` enforced by default
- [ ] Registers `openai/clip-vit-base-patch32` (`512`-d, dual-modal) as the default provider while preserving full backward compatibility for existing inference callers
- [ ] Exposes `GET /models` returning registered models, dimensions, capability flags, and load status
- [ ] Unit and API integration tests verify lazy loading, eviction behavior, plugin registration, `GET /models`, and backward compatibility with existing tests

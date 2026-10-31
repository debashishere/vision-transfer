# 06: Multi-Model Evaluation Harness & MCP Server Parity

**What to build:** Updates the retrieval evaluation harness and MCP server tools so benchmarking, `Domain Adapter` baseline comparison, and AI-agent workflows work consistently across multi-model collections. Agents using MCP can discover available models, create collections with specific `Embedding Provider` and `Vision Enricher` bindings, and receive capability-aware responses when querying collections.

**Blocked by:** 03: Hugging Face Dual-Encoder & Image-Only Provider Families with Modality Guards, 04: Vision Enricher Seam and Best-Effort Ingestion Metadata Enrichment

**Status:** ready-for-agent

- [ ] Retrieval evaluation and adapter-to-baseline comparison resolve each collection's bound `Embedding Provider` instead of a single global model and skip or validate text queries according to `supports_text`
- [ ] Adapter baseline comparison evaluates and persists `Domain Adapter` artifacts at any collection embedding dimension while verifying base provider weights remain frozen
- [ ] MCP server exposes `list_models` and supports optional `embedding_model_id` and `vision_enricher_id` when creating collections
- [ ] MCP `list_collections`, `visual_search`, and `semantic_text_search` reflect collection model bindings and return structured capability errors when modality constraints are violated
- [ ] Tests cover multi-dimension evaluation runs and MCP tool parity across dual-modal, image-only, and enriched collections

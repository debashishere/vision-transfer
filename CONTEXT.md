# Domain Glossary & System Context

## Overview
A domain-agnostic visual search and semantic retrieval microservice designed to act as an extension for any backend requiring visual matching (e-commerce, art, real estate, catalog search).

## Core Concepts & Glossary

### Visual Search Service
The standalone microservice providing visual embedding generation, vector indexing, similarity search, and continuous active learning.
_Avoid_: `Visual Art Arsenal`.

### Model Context Protocol (MCP) Server
An agent-facing interface running alongside the REST API that exposes visual search, ingestion, and collection management tools via JSON-RPC over `stdio` or SSE for LLM agents.
_Avoid_: `mcp_only_service`, `agent_monolith`.

### Dual-Interface Architecture
A software design pattern where a shared domain/inference core is exposed simultaneously via HTTP REST (for standard web backends) and MCP (for AI agents).
_Avoid_: `api_only`, `cli_only`.

### Collection (`collection_id`)
An isolated namespace containing its own vector index, bound `Embedding Provider` configuration, item metadata, and optional `Vision Enricher` (e.g., `apparel`, `home-decor`, `tenant-xyz`).
_Avoid_: `category`, `tenant`, `gallery`, `folder`.

### Item (`item_id`)
The primary searchable entity representing a single visual asset and its vector embedding (e.g., SKU photo, product variant, individual artwork).
_Avoid_: `artwork`, `image_record`, `gallery_item`.

### Ingestion Payload
The structured data representation accepted by the ingestion API, supporting either direct binary multipart uploads or remote CDN image URLs (`image_url`) along with `item_id`, optional `group_id`, and `metadata`.
_Avoid_: `file_stream_only`, `gallery_upload`.

### Group (`group_id`)
An optional logical grouping key assigned to items to enable aggregation and deduplication at query time (e.g., parent product, brand, seller, or artist).
_Avoid_: `artist`, `creator`, `parent_entity`.

### Item Metadata
An optional key-value JSON payload stored alongside an item (e.g., category, price, external URL, tags) returned in search responses or used for post-filtering.
_Avoid_: `artist_details`, `artwork_metadata`.

### Dual-Modal Query
A search request executed against a collection index using an image or (when supported by the collection's `Embedding Provider`) natural language text, optionally constrained by metadata filter expressions.
_Avoid_: `reverse_image_search_only`, `keyword_search`, `clip_only_query`.

### Vector Index
An in-memory or persisted vector database (e.g., FAISS) storing L2-normalized embeddings for fast cosine similarity / inner product search.

### Collection Store
The embedded on-disk storage engine for a collection, combining serialized FAISS binary index files (`faiss.write_index`) with an embedded metadata store (SQLite/JSONL) mapping vector positions to item records.
_Avoid_: `external_db`, `cloud_vector_db`, `ephemeral_ram`.

### Active Learning Loop (Transflow)
A two-stage human/signal-in-the-loop adaptation workflow comprising uncertainty sampling (identifying ambiguous items via K-Means clustering) and supervised contrastive fine-tuning.
_Avoid_: `unsupervised_self_training`, `blind_fine_tuning`.

### Uncertainty Sampling
The algorithmic extraction of boundary items closest to cluster decision thresholds that would yield the highest informational gain if annotated.
_Avoid_: `random_sampling`, `confidence_guessing`.

### Domain Adapter
A lightweight, per-collection projection head or parameter-efficient adapter (e.g. LoRA) trained during active learning to align embeddings to a specific catalog without altering the base `Embedding Provider` weights.
_Avoid_: `global_model_overwrite`, `full_checkpoint_duplication`.

### Embedding Provider
A pluggable inference backend that maps images and optionally natural-language text (`supports_text`) into fixed-dimension L2-normalized vectors for FAISS indexing and similarity search.
_Avoid_: `unified_vlm_plugin`, `generic_ai_model`.

### Vision Enricher
An optional, pluggable perception model (such as a compact edge VLM) executed best-effort during ingestion or active learning to extract structured `Item Metadata` (tags, captions, OCR) without overwriting caller-supplied fields or blocking vector indexing.
_Avoid_: `search_embedder`, `vector_generator`.

### Model Registry
A central catalog that resolves `Embedding Provider` and `Vision Enricher` identifiers, lazy-loads model weights on demand, and bounds memory via an eviction cap.
_Avoid_: `hardcoded_singleton`, `global_model_only`.

### Discovery Pipeline
An internal orchestration workflow that resolves a product name or search phrase into a curated `Collection` of top-ranked `Item`s, persisting query provenance and rank scores in `Item Metadata` and supporting on-demand refresh.
_Avoid_: `standalone_discovery_agent`, `blind_scraper`.

### Image Search Provider
A pluggable web search adapter (e.g., Serper, Google Custom Search API, or an offline test double) that takes a query string and returns candidate image URLs and search-result metadata without scraping raw Google HTML.
_Avoid_: `hardcoded_google_scraper`.

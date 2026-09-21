# Product Requirements Document (PRD)

## Product: Vision Transfer — Domain-Agnostic Visual Search & Semantic Retrieval Platform
**Classification**: Standalone Microservice / Backend Extension  
**Hardware Target**: Apple Silicon M-Series (MPS), NVIDIA GPUs (CUDA), with CPU Fallback  
**Version**: 2.0.0 (Domain-Agnostic Refactor)

---

## 1. Overview & Business Objective
Modern applications across e-commerce, digital asset management, marketplaces, and art platforms require visual discovery: allowing users to search using photos, natural language, or visual cues. Building bespoke vector infrastructure and machine learning pipelines for each backend is complex and cost-prohibitive.

**Vision Transfer** is an extensible, business-domain agnostic microservice that brings visual semantic search, reverse-image discovery, and continuous active learning to any host backend (Node.js, Python, Go, Ruby, etc.) through simple REST APIs.

### Reference Use Cases
1. **E-Commerce & Retail**: Visual product matching, "search by photo" in fashion/furniture, SKU-level discovery, and natural language semantic product search (e.g., "vintage olive trench coat").
2. **Art & Creative Concierge**: Portfolio visual matching, style-to-artist recommendations, commission inspiration search.
3. **Digital Catalogs & Inventory**: Duplicate detection, similar parts matching, automated categorization.

---

## 2. Core Value Propositions
- **Plug-and-Play Backend Extension**: Any host application can integrate visual search without deploying heavy machine learning libraries or external vector databases.
- **Dual-Modal Semantic Discovery**: Unified CLIP-based vector space allows searching by image upload or free-form natural language queries interchangeably.
- **Zero External Vector DB Dependencies**: Embedded durability via local FAISS index snapshots and SQLite metadata provides sub-millisecond restart recovery without managed database overhead.
- **First-Class Namespace Isolation**: A single instance can host isolated collections for multiple tenants, product categories, or environments.
- **Safe Active Learning**: Automated boundary sampling (K-Means) and collection-level adapter fine-tuning continuously increase retrieval relevance for specific catalogs without degrading other collections.

---

## 3. Requirements

### 3.1. Functional Requirements (FR)
- **FR-01 (Collection Namespaces)**: The platform must support creating, listing, inspecting, and deleting isolated collections (`collection_id`).
- **FR-02 (Two-Tier Entity Ingestion)**: The system must ingest visual items associating a unique `item_id`, an optional rollup `group_id` (e.g. parent product, brand, artist), and an arbitrary JSON `metadata` payload.
- **FR-03 (Dual Ingestion Formats)**: The platform must support both direct binary file uploads (`multipart/form-data`) and batch JSON payloads containing remote image URLs (`image_url`).
- **FR-04 (Dual-Modal Retrieval)**: Given an image file OR a natural language text query, the platform must query the collection index and return top-k ranked matches with similarity scores.
- **FR-05 (Dynamic Group Rollup & Deduplication)**: When `group_by=true`, search results must deduplicate and return unique `group_id` entities rather than multiple items belonging to the same group.
- **FR-06 (Metadata Filtering)**: Queries must support optional key-value JSON filters to narrow search candidates (e.g. `{"category": "footwear", "in_stock": true}`).
- **FR-07 (Embedded Durability)**: All indexed vectors and item metadata must automatically persist to local disk and reload seamlessly on process restart.
- **FR-08 (Active Learning & Domain Adapters)**: The system must provide uncertainty boundary sampling via K-Means clustering and background fine-tuning of collection-specific projection adapters.
- **FR-09 (Model Context Protocol Interface)**: The system must expose native MCP tools via `stdio`/SSE alongside the REST API, enabling AI agents and LLMs to query and manage collections directly.

### 3.2. Non-Functional Requirements (NFR)
- **NFR-01 (Inference Latency)**: Image and text vector inference + FAISS search must complete in `< 50ms` on Apple Silicon (MPS) or NVIDIA (CUDA) for collections up to 100,000 items.
- **NFR-02 (Memory Safety)**: Memory footprint for 100k items must remain `< 2GB` RAM. Uploaded files must be processed via streamed temporary directories and strictly pruned on completion.
- **NFR-03 (Fault Isolation)**: Heavy operations like active learning fine-tuning or bulk ingestion must execute asynchronously without blocking concurrent search queries.
- **NFR-04 (Hardware Resilience)**: The engine must automatically detect and bind to Apple Silicon `mps` or NVIDIA `cuda`, gracefully falling back to `cpu` if hardware acceleration is unavailable.

---

## 4. API Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/collections` | Initialize a new isolated collection |
| `GET` | `/collections` | List all collections with status and item counts |
| `DELETE` | `/collections/{id}` | Purge a collection and its on-disk index |
| `POST` | `/collections/{id}/items` | Ingest items via remote URLs (JSON batch) |
| `POST` | `/collections/{id}/items/upload` | Ingest items via direct binary files (Multipart) |
| `POST` | `/collections/{id}/search` | Query collection using Image OR Text with filters |
| `POST` | `/collections/{id}/active-learning/sample` | Extract boundary items for labeling |
| `POST` | `/collections/{id}/active-learning/fine-tune` | Train domain adapter with labeled pairs |
| `GET` | `/health` | Service health, hardware acceleration device, and index stats |
# Vision Transfer

**Domain-Agnostic Visual Search, Semantic Retrieval, and Active-Learning Microservice**

[![CI](https://github.com/debashishere/vision-transfer/actions/workflows/ci.yml/badge.svg)](https://github.com/debashishere/vision-transfer/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688.svg)](https://fastapi.tiangolo.com/)
[![MCP](https://img.shields.io/badge/MCP-stdio%20server-purple.svg)](https://modelcontextprotocol.io/)

Vision Transfer is a standalone, headless microservice that adds **dual-modal (image + natural language) similarity search**, **per-collection model binding**, **best-effort edge-VLM metadata enrichment**, and **isolated active learning** to any host backend or AI agent—with **zero external vector database dependencies**.

> **Scope Note**: Vision Transfer is intentionally designed as a headless backend extension. It provides a FastAPI REST API (with interactive Swagger `/docs` and ReDoc `/redoc`) and a native Model Context Protocol (MCP) server for LLM agents, rather than a standalone consumer frontend UI.

---

## Why This Project Stands Out (Engineering Highlights)

| Pillar | What Was Built | Why It Matters |
| :--- | :--- | :--- |
| **Dual-Interface Core** | FastAPI REST API (`main.py`) + native MCP `stdio` server (`mcp_server.py`) sharing one inference and storage core. | Traditional backends integrate over HTTP; LLM agents integrate natively via tool calls with behavioral parity. |
| **Zero External Vector DB** | Per-collection `IndexFlatIP` FAISS snapshots (`index.faiss`), embedded SQLite metadata (`metadata.db`), `config.json`, and `adapter.pt`. | Sub-millisecond cold-boot recovery (`rehydrate_all()`) and transactional batch rollback without operating Pinecone/Milvus/Qdrant. |
| **Pluggable Multi-Model Registry** | Lazy-loading `ModelRegistry` with an LRU memory eviction cap (`VISION_TRANSFER_MAX_LOADED_MODELS`), per-collection model binding, and modality guards. | Host multiple domains side by side (e.g., SigLIP 768-d, OpenCLIP 512-d, CLIP 512-d, DINOv2 384-d image-only) within bounded RAM. |
| **Split Perception Seam** | Decoupled `VisionEnricher` interface with `MirageVisionEnricher` (`cactus-compute/mirage-22m`) running best-effort during ingestion. | Extracts `objects`, `ocr_text`, and `scene_description` without overwriting caller metadata or blocking vector indexing on timeout/failure. |
| **Safe Active Learning** | K-Means boundary uncertainty sampling + lightweight `DomainAdapter` projection head trained asynchronously per collection. | Adapts retrieval to a catalog's vocabulary/domain while keeping base foundation weights frozen and other collections untouched. |
| **Production Telemetry & CI Gates** | Structured JSON logs with secret/image redaction, Prometheus `/metrics`, offline retrieval evaluator, and CI quality gate. | Model and adapter changes are measured with Recall@K, MRR, nDCG, group recall, filter correctness, and latency histograms. |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients & Integrations"]
        Backend["Host Backend / Storefront / App"]
        Agent["LLM / AI Agent"]
        Obs["Prometheus / Log Collector"]
    end

    subgraph Interfaces["Dual Interface Layer"]
        REST["FastAPI REST API (main.py)"]
        MCP["MCP Server over stdio (mcp_server.py)"]
    end

    subgraph Core["Shared Domain & Inference Core"]
        CM["CollectionManager (core/collection_manager.py)"]
        MR["ModelRegistry + LRU Cache (core/model_registry.py)"]
        Enrich["Best-Effort Enricher Seam (core/enrichment.py)"]
        AL["Active Learning & DomainAdapter (service/domain_adapter.py)"]
    end

    subgraph Backends["Models & Embedded Storage"]
        Providers["Embedding Providers: CLIP / SigLIP / OpenCLIP / DINOv2"]
        Mirage["Vision Enricher: Mirage-22M"]
        Disk["storage/collections/<collection_id>/ (index.faiss, metadata.db, config.json, adapter.pt)"]
    end

    Backend -->|HTTP/JSON & Multipart| REST
    Agent -->|JSON-RPC stdio| MCP
    Obs -->|GET /metrics| REST

    REST --> CM
    MCP --> CM
    REST --> AL
    REST --> MR
    MCP --> MR
    REST --> Enrich
    MCP --> Enrich

    MR --> Providers
    Enrich --> Mirage
    CM --> Disk
    AL --> CM
```

### Key Architectural Decisions
All major design trade-offs are documented as Architecture Decision Records in [`docs/adr/`](docs/adr/):
* [0001 — Two-Tier Entity Model (`item_id` + `group_id`)](docs/adr/0001-two-tier-entity-model.md)
* [0002 — Collection Namespace Isolation](docs/adr/0002-collection-namespace-isolation.md)
* [0003 — Embedded Local Snapshot Persistence](docs/adr/0003-embedded-local-snapshot-persistence.md)
* [0004 — Dual-Modal Search (L2-Normalized Inner Product)](docs/adr/0004-dual-modal-search.md)
* [0005 — Active Learning with Per-Collection Domain Adapters](docs/adr/0005-active-learning-domain-adapters.md)
* [0006 — Dual Ingestion Protocol (Remote URL/Path & Multipart Upload)](docs/adr/0006-dual-ingestion-protocol.md)
* [0007 — Dual Interface: REST and MCP](docs/adr/0007-dual-interface-rest-and-mcp.md)
* [0008 — Split Embedding Provider and Vision Enricher Plugins](docs/adr/0008-split-embedding-and-enrichment-plugins.md)
* [0009 — Per-Collection Embedding Provider Binding](docs/adr/0009-per-collection-embedding-binding.md)

---

## Core Capabilities

### 1. Collection Lifecycle & Multi-Model Binding
* Create isolated collections (`collection_id`) bound to a specific `embedding_model_id` and optional `vision_enricher_id`.
* Automatic hardware acceleration detection: **Apple Silicon (`mps`)**, **NVIDIA (`cuda`)**, with **CPU fallback**.
* Built-in registered embedding providers:
  * `openai/clip-vit-base-patch32` (512-d, image + text, default)
  * `google/siglip-base-patch16-224` (768-d, image + text)
  * `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (512-d, image + text)
  * `facebook/dinov2-small` (384-d, image-only)
* Safe rebinding via `PATCH /collections/{collection_id}` when empty; `409 Conflict` once items are indexed to prevent mixed vector geometries.

### 2. Dual Ingestion & Best-Effort Enrichment
* **Batch URL / Local Path Ingestion**: `POST /collections/{collection_id}/items` (and MCP `ingest_items`) with per-item error isolation (`failed_items`).
* **Direct Binary Multipart Upload**: `POST /collections/{collection_id}/items/upload` with streaming temp cleanup.
* **Best-Effort Vision Enrichment**: If bound to a `VisionEnricher` (e.g., `cactus-compute/mirage-22m`), runs under a configurable timeout, merges extracted `objects`, `ocr_text`, and `scene_description` without overwriting caller-supplied fields, and emits `warnings` rather than failing ingestion on enricher errors.

### 3. Search, Rollup & Metadata Filtering
* **Image or Text Queries**: `POST /collections/{collection_id}/search` (JSON or multipart form) and MCP `visual_search` / `semantic_text_search`.
* **Dynamic Group Rollup**: `group_by=true` deduplicates multiple variants/assets sharing a `group_id`.
* **Expressive Post-Filtering with Progressive Over-Fetching**: Supports `$eq`/`==`, `$ne`/`!=`, `$gt`/`>`, `$gte`/`>=`, `$lt`/`<`, `$lte`/`<=`, `$in`/`in`, `$contains`/`contains`, and scalar-in-list matching while progressively widening FAISS `fetch_k` until `top_k` results are filled or the index is exhausted.

### 4. Active Learning (Transflow)
* **Uncertainty Sampling**: `POST /collections/{collection_id}/active-learning/sample` applies K-Means clustering on indexed vectors to return boundary items furthest from cluster centroids (`distance_to_centroid`).
* **Background Adapter Fine-Tuning**: `POST /collections/{collection_id}/active-learning/fine-tune` returns `202 Accepted` and trains the collection's identity-initialized linear `DomainAdapter` (`adapter.pt`) against labeled `(item_id, text)` pairs with per-collection locking and frozen base weights.

### 5. Evaluation, Benchmarks & CI Quality Gates
* **Offline Retrieval Evaluator**: Computes Recall@1/5/10, MRR, nDCG@5/10, group recall, hard-negative pass rate, filter correctness, empty-result correctness, and p50/p95/p99 latency ([`service/evaluator.py`](service/evaluator.py)).
* **Benchmark Governance**: Enforces access classification, `ci_safe` redaction, group/time-disjoint splits, and `labels_digest` integrity ([`service/benchmark.py`](service/benchmark.py)).
* **Release Quality Gate**: Enforces threshold checks in CI before merge ([`service/quality_gate.py`](service/quality_gate.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Quick Start

### Prerequisites
* Python `3.13` (recommended, matches CI)
* Virtual environment (`venv` or `.venv`)

### 1. Start the REST API Server
```bash
./run.sh api
```
* REST API: `http://127.0.0.1:8000`
* Swagger UI: `http://127.0.0.1:8000/docs`
* ReDoc: `http://127.0.0.1:8000/redoc`
* Prometheus Metrics: `http://127.0.0.1:8000/metrics`

For a step-by-step interactive test flow in Swagger UI, see [`docs/SWAGGER-TEST-WALKTHROUGH.md`](docs/SWAGGER-TEST-WALKTHROUGH.md).

### 2. Start the MCP Server (for LLM / AI Agents)
```bash
./run.sh mcp
```
Runs `mcp_server.py` over `stdio` transport (stdout is reserved for JSON-RPC; startup diagnostics go to `stderr`).

### 3. Run Tests, Quality Gate & Benchmarks
```bash
./run.sh test        # Run full pytest suite
./run.sh gate        # Run fast fixture retrieval evaluator + quality gate
./run.sh benchmark   # Run representative-v1 benchmark with CI-safe redaction
```

---

## Configuration (Environment Variables)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HOST` | `0.0.0.0` | Uvicorn bind address (`run.sh`) |
| `PORT` | `8000` | Uvicorn bind port (`run.sh`) |
| `RELOAD` | `false` | Enable hot-reload in dev mode (`run.sh`) |
| `WORKERS` | `1` | Number of Uvicorn worker processes (`run.sh`) |
| `LOG_LEVEL` | `info` | Uvicorn log verbosity (`run.sh`) |
| `STORAGE_PATH` | `./storage` | Root directory for persisted collection snapshots |
| `VISION_TRANSFER_MAX_LOADED_MODELS` | `2` | LRU eviction cap for simultaneously loaded models |
| `VISION_TRANSFER_MODELS_CONFIG` | unset | JSON string or file path defining extra HF embedding providers |
| `VISION_TRANSFER_MIRAGE_MODEL_PATH` | unset | Local weights path for `cactus-compute/mirage-22m` |
| `VISION_TRANSFER_ENRICHER_TIMEOUT_SECONDS` | `10.0` | Per-item timeout for best-effort `VisionEnricher` execution |

---

## Documentation Index

* **[API Reference (REST & MCP)](docs/API.md)** — Complete endpoint contracts, request/response schemas, filter operators, error codes, and MCP tool specifications.
* **[Swagger Test Walkthrough](docs/SWAGGER-TEST-WALKTHROUGH.md)** — End-to-end manual walkthrough using `/docs`.
* **[Training & Evaluation Harness](docs/TRAINING-EVALUATION-HARNESS.md)** — Metrics contract, benchmark governance, CI quality gate, and observability design.
* **[Architecture Decision Records](docs/adr/)** — Design rationale for the core architecture (`0001`–`0009`).

---

## Repository Structure

```text
vision-transfer/
├── main.py                      # FastAPI REST API + lifespan rehydration
├── mcp_server.py                # MCP stdio server for AI agents
├── run.sh                       # Unified runner (api | mcp | test | eval | gate | benchmark)
├── core/
│   ├── engine.py                # Default CLIP ViT-B/32 inference engine & device selection
│   ├── model_registry.py        # Pluggable EmbeddingProvider/VisionEnricher registry + LRU cache
│   ├── hf_providers.py          # Config-driven Hugging Face providers (SigLIP, OpenCLIP, DINOv2)
│   ├── mirage_enricher.py       # Cactus Compute Mirage-22M edge VLM enricher plugin
│   ├── enrichment.py            # Best-effort enrichment timeout & non-overwriting metadata merge
│   ├── collection_manager.py    # FAISS + SQLite persistence, filtering, group rollup, K-Means sampling
│   └── observability.py         # Structured JSON logs (with redaction) & Prometheus metrics
├── service/
│   ├── domain_adapter.py        # Per-collection DomainAdapter training & locking
│   ├── evaluator.py             # Offline retrieval metrics & multi-model evaluation
│   ├── benchmark.py             # Versioned benchmark validation, CI-safe redaction & history
│   └── quality_gate.py          # CI metric threshold verification
├── benchmarks/representative-v1/ # Versioned multi-split evaluation benchmark
├── ci/fixtures/                 # Deterministic smoke fixtures for CI
├── docs/                        # API reference, walkthroughs, evaluation docs & ADRs
└── tests/                       # Unit, API, MCP parity, durability, and regression tests
```

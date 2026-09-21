# High-Level Design (HLD) & Low-Level Design (LLD): Domain-Agnostic Visual Search Platform

## Document Metadata
- **System**: Domain-Agnostic Visual Search & Retrieval Engine ("Vision Transfer")
- **Target Deployment**: Microservice / Backend Extension (FastAPI + PyTorch MPS/CUDA/CPU + FAISS)
- **Primary Use Cases**: E-Commerce Catalog Search, Reverse Image Search, Digital Assets & Artwork Matching, Similar Product Discovery

---

# Part 1: High-Level Design (HLD)

## 1. Overview & Purpose
The Visual Search Platform is an independent, high-performance microservice that acts as an extensible visual search and semantic retrieval plug-in for any primary backend (e.g. Node.js, Python/Django, Ruby, Go, Java). 

Rather than binding to a single business vertical (such as artwork or artists), the platform operates on generic domain primitives: **Collections**, **Items**, **Groups**, and **Metadata**. It enables upstream services to execute dual-modal visual and semantic searches (image-to-image, text-to-image, and metadata-filtered queries) with embedded durability and active learning capabilities.

## 2. System Architecture

```
+-----------------------------------------------------------------------------------------+
|                               HOST BACKENDS & AI AGENTS                                 |
|   - Backends: E-Commerce Storefront, Mobile App, Art Concierge, Admin Dashboard         |
|   - Agents: Claude Code, Cursor, Copilot, Antigravity, LLM Shopping Assistants          |
+-----------------------------------------------------------------------------------------+
                    |                                                   |
        (HTTP REST API: JSON/Multipart)                        (MCP: JSON-RPC / stdio)
                    |                                                   |
                    v                                                   v
+---------------------------------------------------+   +---------------------------------+
|              FASTAPI REST GATEWAY                 |   |           MCP SERVER            |
|  - Ingestion Controller (Binary & Remote URLs)    |   |  - Tool: visual_search          |
|  - Search Controller (Dual-Modal + Filters)       |   |  - Tool: semantic_text_search   |
|  - Collection Manager (Snapshots & Recovery)      |   |  - Tool: ingest_items           |
|  - Active Learning Controller (Transflow)         |   |  - Tool: list_collections       |
+---------------------------------------------------+   +---------------------------------+
                    \                                                   /
                     \                                                 /
                      v                                               v
+-----------------------------------------------------------------------------------------+
|                                  SHARED CORE ENGINE                                     |
|  +-----------------------------------------------------------------------------------+  |
|  |                         INFERENCE & MODEL RUNTIME                                 |  |
|  |  - Base Vision-Language Backbone: CLIP ViT-B/32 (512-dim normalized vectors)      |  |
|  |  - Hardware Acceleration: Apple Silicon MPS / NVIDIA CUDA / CPU Fallback          |  |
|  |  - Per-Collection Projection Heads / LoRA Adapters (Domain Specific)              |  |
|  +-----------------------------------------------------------------------------------+  |
|                                                                                         |
|  +-----------------------------------------------------------------------------------+  |
|  |                 ISOLATED NAMESPACE COLLECTIONS (Memory & Local Storage)           |  |
|  |                                                                                   |  |
|  |  [Collection: apparel]          [Collection: furniture]     [Collection: artwork] |  |
|  |  - FAISS IndexFlatIP            - FAISS IndexFlatIP         - FAISS IndexFlatIP   |  |
|  |  - SQLite/JSONL Item Metadata   - SQLite/JSONL Item Meta    - SQLite/JSONL Meta   |  |
|  |  - Disk Snapshots (.index/.db)  - Disk Snapshots            - Disk Snapshots      |  |
|  +-----------------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------------+
```

## 3. Core Architectural Principles
1. **Business Domain Agnostic**: Uses generic entities (`collection_id`, `item_id`, `group_id`, `metadata`) capable of representing e-commerce SKUs, parent products, brands, art portfolios, or generic media.
2. **Namespace Isolation**: Multi-collection support isolates vector spaces, index memory, and search recall per catalog.
3. **Embedded Durability**: FAISS binary indices and item metadata persist locally (`faiss.write_index` + SQLite), surviving service restarts without external DB dependencies.
4. **Dual-Modal Semantic Discovery**: Unified search endpoint accepts visual images or natural language queries, projecting both into the shared CLIP vector space.
5. **Safe Active Learning**: Continuous model adaptation trains isolated collection adapters rather than corrupting the global base CLIP model.

---

# Part 2: Low-Level Design (LLD)

## 1. Data Model & Storage Schema

### 1.1. Entity Hierarchy
- **Collection (`collection_id: str`)**: Top-level namespace partitioning vector indices and metadata stores.
- **Item (`item_id: str`)**: Primary indexed entity representing a single visual image vector.
- **Group (`group_id: Optional[str]`)**: Secondary aggregation key (e.g. `parent_product_id`, `brand_id`, `artist_id`, `merchant_id`).
- **Metadata (`metadata: dict`)**: Arbitrary JSON payload for filtering and presentation (e.g., `{"price": 49.99, "category": "sneakers", "url": "https://..."}`).

### 1.2. Vector Storage & Indexing
- **Index Type**: `faiss.IndexFlatIP(512)`
- **Vector Metric**: Inner Product on L2-normalized vectors (mathematically identical to Cosine Similarity, zero index distortion).
- **Index Snapshots**: Saved to disk under `storage/collections/{collection_id}/index.faiss`.

### 1.3. Metadata Store (Embedded SQLite)
Each collection maintains an isolated SQLite database file `storage/collections/{collection_id}/metadata.db`:
```sql
CREATE TABLE IF NOT EXISTS items (
    vector_id INTEGER PRIMARY KEY,   -- Parallel 0-indexed offset in FAISS
    item_id TEXT NOT NULL,           -- Unique domain entity ID (SKU, image ID)
    group_id TEXT,                   -- Aggregation / rollup key (product, brand, artist)
    metadata_json TEXT,              -- Arbitrary JSON attributes
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_items_item_id ON items(item_id);
CREATE INDEX IF NOT EXISTS idx_items_group_id ON items(group_id);
```

---

## 2. Component Specifications

### 2.1. `core/engine.py` (Inference & Model Manager)
- **Class**: `InferenceEngine` (Singleton)
- **Backbone**: `CLIPModel` & `CLIPProcessor` (`openai/clip-vit-base-patch32`)
- **Device Support**: Auto-detects `mps` (Apple Silicon M-series), `cuda` (NVIDIA), or `cpu`.
- **Core Methods**:
  - `embed_image(image: PIL.Image) -> np.ndarray`: Produces 512-dim L2-normalized float32 vector.
  - `embed_text(text: str) -> np.ndarray`: Produces 512-dim L2-normalized float32 vector.
  - `embed_images_batch(images: list[PIL.Image]) -> np.ndarray`: Vectorized batch inference.

### 2.2. `core/collection_manager.py` (Collection & Index Orchestrator)
- **Class**: `CollectionManager` (Singleton)
- **Responsibilities**:
  - Loads and caches active `CollectionInstance`s in memory.
  - Automates disk persistence and auto-recovery on service boot.
  - Provides thread-safe read/write locks per collection during ingest and training.

### 2.3. `service/recommender.py` (Search & Query Service)
- **Responsibilities**:
  - Queries collection FAISS index with image or text embeddings.
  - Over-fetches results (`top_k * 3`) to allow metadata filtering and group deduplication.
  - Resolves vector offsets to SQLite item records.
  - Performs dynamic grouping when `group_by=true`.

### 2.4. `service/transflow_trainer.py` (Active Learning & Domain Adaptation)
- **Responsibilities**:
  - **Uncertainty Sampling**: Computes K-Means clustering on collection embeddings, extracts boundary points furthest from centroids, and returns candidates for review.
  - **Fine-Tuning**: Trains a per-collection linear projection head or LoRA adapter using contrastive CrossEntropyLoss on supervised image-text or positive-negative pairs.

### 2.5. `mcp/server.py` (Model Context Protocol Interface)
- **Class**: `VisionTransferMCPServer`
- **Protocol**: JSON-RPC over `stdio` or SSE using the official `mcp` SDK.
- **Responsibilities**:
  - Exposes core engine capabilities as first-class tools to LLM agents.
  - Formats results into structured text and image blocks compatible with agent reasoning context.

---

## 3. REST API Contracts

### 3.1. Collection Management

#### Create Collection
- **`POST /collections`**
- **Payload**:
  ```json
  {
    "collection_id": "ecommerce_apparel",
    "description": "Footwear and clothing catalog",
    "dimension": 512
  }
  ```
- **Response (201 Created)**:
  ```json
  {
    "status": "success",
    "collection_id": "ecommerce_apparel",
    "message": "Collection initialized successfully"
  }
  ```

#### List Collections
- **`GET /collections`**
- **Response (200 OK)**:
  ```json
  {
    "status": "success",
    "collections": [
      {
        "collection_id": "ecommerce_apparel",
        "total_items": 24500,
        "device": "mps"
      }
    ]
  }
  ```

---

### 3.2. Item Ingestion

#### Ingest via Remote URLs (Batch JSON)
- **`POST /collections/{collection_id}/items`**
- **Content-Type**: `application/json`
- **Payload**:
  ```json
  {
    "items": [
      {
        "item_id": "sku_9821_black",
        "group_id": "prod_running_shoes_9821",
        "image_url": "https://cdn.store.com/images/9821_blk.jpg",
        "metadata": {
          "brand": "AeroRun",
          "category": "footwear",
          "price": 129.99,
          "in_stock": true
        }
      }
    ]
  }
  ```
- **Response (200 OK)**:
  ```json
  {
    "status": "success",
    "ingested_count": 1,
    "collection_id": "ecommerce_apparel"
  }
  ```

#### Ingest via Direct File Uploads (Multipart)
- **`POST /collections/{collection_id}/items/upload`**
- **Content-Type**: `multipart/form-data`
- **Form Fields**:
  - `files`: list of binary image files
  - `item_ids`: JSON array or comma-separated strings
  - `group_id`: Optional common group ID
  - `metadata`: Optional JSON metadata string

---

### 3.3. Dual-Modal Search & Retrieval

#### Search by Image or Text
- **`POST /collections/{collection_id}/search`**
- **Content-Type**: `multipart/form-data` OR `application/json`
- **Parameters**:
  - `file`: (Optional binary image)
  - `query_text`: (Optional natural language query, e.g. "minimalist retro running sneaker")
  - `top_k`: (Optional int, default `10`)
  - `group_by`: (Optional bool, default `false`). If `true`, returns unique `group_id`s.
  - `filter`: (Optional JSON metadata filter, e.g. `{"category": "footwear"}`)
- **Response (200 OK)**:
  ```json
  {
    "status": "success",
    "collection_id": "ecommerce_apparel",
    "query_modality": "image",
    "total_matches": 2,
    "results": [
      {
        "item_id": "sku_9821_black",
        "group_id": "prod_running_shoes_9821",
        "similarity_score": 0.892,
        "metadata": {
          "brand": "AeroRun",
          "price": 129.99
        }
      },
      {
        "item_id": "sku_1044_white",
        "group_id": "prod_sneaker_1044",
        "similarity_score": 0.841,
        "metadata": {
          "brand": "Stride",
          "price": 95.00
        }
      }
    ]
  }
  ```

---

### 3.4. Active Learning & Domain Adaptation

#### Sample Uncertain Boundary Items
- **`POST /collections/{collection_id}/active-learning/sample`**
- **Payload**:
  ```json
  {
    "sample_size": 25,
    "strategy": "kmeans_boundary"
  }
  ```
- **Response (200 OK)**:
  ```json
  {
    "status": "success",
    "candidate_items": [
      {
        "item_id": "sku_5510_grey",
        "distance_to_centroid": 0.452,
        "metadata": { "category": "cross-training" }
      }
    ]
  }
  ```

#### Supervised Fine-Tuning Pass
- **`POST /collections/{collection_id}/active-learning/fine-tune`**
- **Payload**:
  ```json
  {
    "pairs": [
      {
        "item_id": "sku_5510_grey",
        "label_text": "breathable knit trail runner"
      }
    ],
    "epochs": 3,
    "learning_rate": 5e-5
  }
  ```
- **Response (202 Accepted)**:
  ```json
  {
    "status": "accepted",
    "message": "Domain adapter fine-tuning initiated in background",
    "collection_id": "ecommerce_apparel"
  }
  ```

---

## 4. Model Context Protocol (MCP) Tool Contracts

The MCP server registers the following tools for consumption by AI agents:

### 4.1. `visual_search`
- **Description**: Search a collection for visually similar items given an image path or URL.
- **Parameters**:
  - `collection_id` (string, required): Collection to search.
  - `image_source` (string, required): Local file path or HTTP URL of inspiration image.
  - `top_k` (integer, optional, default=5): Number of matches to return.
  - `group_by` (boolean, optional, default=false): Whether to deduplicate by `group_id`.

### 4.2. `semantic_text_search`
- **Description**: Search a visual collection using natural language descriptive text.
- **Parameters**:
  - `collection_id` (string, required): Collection to search.
  - `query_text` (string, required): Descriptive prompt (e.g., "vintage high-top basketball shoes").
  - `top_k` (integer, optional, default=5): Number of matches to return.
  - `filter` (object, optional): Key-value metadata constraints.

### 4.3. `ingest_items`
- **Description**: Add items to a collection from remote image URLs or local files with metadata.
- **Parameters**:
  - `collection_id` (string, required): Target collection.
  - `items` (array of objects, required): Items with `item_id`, `image_url` or `image_path`, optional `group_id`, and `metadata`.

### 4.4. `list_collections`
- **Description**: Inspect all available collections, item counts, and status.
- **Parameters**: None.

---

## 5. Hardware Optimization & Operational Characteristics

1. **Apple Silicon M-Series (MPS) & NVIDIA (CUDA)**:
   - Inference uses `float16` or `float32` tensors on `mps`/`cuda`.
   - Batch size for embedding during ingestion defaults to 32 to prevent VRAM allocation spikes.
2. **Safe Background Execution**:
   - Training tasks use separate locks and run on evaluation copies of projection heads to prevent blocking concurrent search queries.
3. **Zero Orphaned Disk Leaks**:
   - Binary uploads and temporary batch files are processed within managed context handlers (`tempfile.mkdtemp` + guaranteed `shutil.rmtree` cleanup).
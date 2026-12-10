# Vision Transfer API Reference (REST & MCP)

Vision Transfer exposes two interfaces backed by the same `CollectionManager`, `ModelRegistry`, and inference core:

1. **HTTP REST API** ([`main.py`](../main.py)) — for host backends, web/mobile services, and CI/ops automation.
   * Interactive docs when running locally:
     * Swagger UI: `http://127.0.0.1:8000/docs`
     * ReDoc: `http://127.0.0.1:8000/redoc`
     * OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`
2. **Model Context Protocol (MCP) Server** ([`mcp_server.py`](../mcp_server.py)) — for LLM agents over `stdio` transport.

---

## Table of Contents

- [Conventions & Validation Rules](#conventions--validation-rules)
- [REST API Endpoints](#rest-api-endpoints)
  - [Collections](#collections)
  - [Ingestion](#ingestion)
  - [Search](#search)
  - [Active Learning](#active-learning)
  - [System & Observability](#system--observability)
- [Metadata Filter Reference](#metadata-filter-reference)
- [MCP Server Tools](#mcp-server-tools)
- [Error Status Codes](#error-status-codes)

---

## Conventions & Validation Rules

* **`collection_id`**: Must match `^[a-zA-Z0-9_-]+$`.
* **`embedding_model_id`**: Must match a registered `EmbeddingProvider` (defaults to `openai/clip-vit-base-patch32`).
* **Immutability After Indexing**: Once a collection has `total_items > 0`, its `embedding_model_id` cannot be changed (`409 Conflict`).
* **Modality Guards**: Collections bound to image-only providers (e.g., `facebook/dinov2-small`) reject text search and text-paired fine-tuning.
* **Similarity Scores**: Returned vectors are L2-normalized and indexed in FAISS `IndexFlatIP`, so `similarity_score` corresponds to cosine similarity (rounded to 4 decimal places).

---

## REST API Endpoints

### Collections

#### `POST /collections` — Create Collection
Creates an isolated collection namespace bound to an `EmbeddingProvider` and optional `VisionEnricher`.

* **Status**: `201 Created`
* **Request Body** (`application/json`):
  ```json
  {
    "collection_id": "apparel_catalog",
    "description": "Footwear and outerwear visual catalog",
    "metadata": { "owner": "ecommerce-team" },
    "embedding_model_id": "google/siglip-base-patch16-224",
    "vision_enricher_id": null
  }
  ```
  * `collection_id` (`string`, required)
  * `description` (`string | null`, optional)
  * `metadata` (`object | null`, optional)
  * `embedding_model_id` (`string | null`, optional; defaults to `openai/clip-vit-base-patch32`)
  * `vision_enricher_id` (`string | null`, optional; validated for runtime/weights availability if provided)
* **Response** (`201`):
  ```json
  {
    "status": "success",
    "collection_id": "apparel_catalog",
    "embedding_model_id": "google/siglip-base-patch16-224",
    "dimension": 768,
    "vision_enricher_id": null,
    "message": "Collection created successfully."
  }
  ```

#### `GET /collections` — List Collections
Returns all active collections with model bindings, item counts, and persistence flags.

* **Response** (`200`):
  ```json
  {
    "status": "success",
    "collections": [
      {
        "collection_id": "apparel_catalog",
        "embedding_model_id": "google/siglip-base-patch16-224",
        "dimension": 768,
        "vision_enricher_id": null,
        "total_items": 120,
        "description": "Footwear and outerwear visual catalog",
        "metadata": { "owner": "ecommerce-team" },
        "persisted": true
      }
    ]
  }
  ```

#### `PATCH /collections/{collection_id}` — Update Collection
Updates `description`, `metadata`, or rebinds `embedding_model_id` (only allowed when the collection is empty; returns `409 Conflict` if `total_items > 0`).

* **Request Body** (`application/json`):
  ```json
  {
    "description": "Updated catalog description",
    "metadata": { "tier": "prod" },
    "embedding_model_id": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
  }
  ```
* **Response** (`200`):
  ```json
  {
    "status": "success",
    "collection_id": "apparel_catalog",
    "embedding_model_id": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    "dimension": 512,
    "message": "Collection updated successfully."
  }
  ```

#### `DELETE /collections/{collection_id}` — Delete Collection
Closes SQLite handles, clears memory state, and purges `storage/collections/{collection_id}/` from disk.

* **Response** (`200`):
  ```json
  {
    "status": "success",
    "collection_id": "apparel_catalog",
    "message": "Collection deleted successfully."
  }
  ```

---

### Ingestion

#### `POST /collections/{collection_id}/items` — Batch JSON Ingestion
Ingests items from either local `image_path` or remote `image_url` (exactly one must be supplied per item). Runs any bound `VisionEnricher` best-effort without overwriting caller-provided metadata keys.

* **Request Body** (`application/json`):
  ```json
  {
    "items": [
      {
        "item_id": "sku_shoe_01_red",
        "image_url": "https://cdn.example.com/shoes/01-red.jpg",
        "group_id": "sku_shoe_01",
        "metadata": {
          "category": "footwear",
          "color": "red",
          "price": 89.99,
          "in_stock": true
        }
      }
    ]
  }
  ```
* **Response** (`200`):
  ```json
  {
    "status": "success",
    "collection_id": "apparel_catalog",
    "ingested_count": 1,
    "total_items": 1,
    "failed_items": [],
    "warnings": []
  }
  ```
  * `failed_items`: Per-item errors (e.g., duplicate `item_id` in batch, invalid source, fetch/decode failure).
  * `warnings`: Non-fatal `VisionEnricher` timeouts or runtime warnings (vector indexing still completes).

#### `POST /collections/{collection_id}/items/upload` — Multipart Binary Upload
Ingests raw uploaded image files via `multipart/form-data`.

* **Form Fields**:
  * `files` (or `file`): One or more binary image files (required).
  * `item_ids`: JSON array string (e.g. `["id1","id2"]`), comma-separated string, or repeated `item_ids` form entries matching file count (required).
  * `group_id` (`string`, optional): Shared group key applied to the upload batch.
  * `metadata` (`string`, optional): JSON object applied to all files, or JSON array of objects/nulls matching file count.
* **Example (`curl`)**:
  ```bash
  curl -X POST "http://127.0.0.1:8000/collections/apparel_catalog/items/upload" \
    -F "files=@./shoe_a.png" \
    -F "files=@./shoe_b.png" \
    -F 'item_ids=["shoe_a","shoe_b"]' \
    -F "group_id=shoe_family_1" \
    -F 'metadata={"category":"footwear"}'
  ```
* **Response** (`200`): Same envelope as `POST /collections/{collection_id}/items`.

---

### Search

#### `POST /collections/{collection_id}/search` — Dual-Modal Search
Searches a collection using **either** natural language (`query_text`) **or** an uploaded image (`file`)—never both.

Supports two content types:
1. **`application/json`** (text search):
   ```json
   {
     "query_text": "red running shoe",
     "top_k": 5,
     "group_by": true,
     "filter": {
       "category": "footwear",
       "price": { "$lte": 120 }
     }
   }
   ```
2. **`multipart/form-data`** (image upload or form text search):
   * `file` (uploaded image file) **or** `query_text` (string)
   * `top_k` (integer `>= 1`, default `5`)
   * `group_by` (`true`/`false`, default `false`)
   * `filter` (optional JSON-encoded object string)

* **Example (`curl` image search)**:
  ```bash
  curl -X POST "http://127.0.0.1:8000/collections/apparel_catalog/search" \
    -F "file=@./query.png" \
    -F "top_k=5" \
    -F "group_by=true" \
    -F 'filter={"category":"footwear"}'
  ```

* **Response** (`200`):
  ```json
  {
    "status": "success",
    "collection_id": "apparel_catalog",
    "query_modality": "image",
    "total_results": 1,
    "results": [
      {
        "item_id": "sku_shoe_01_red",
        "group_id": "sku_shoe_01",
        "similarity_score": 0.9412,
        "metadata": {
          "category": "footwear",
          "color": "red",
          "price": 89.99,
          "in_stock": true
        }
      }
    ]
  }
  ```

---

### Active Learning

#### `POST /collections/{collection_id}/active-learning/sample` — Uncertainty Sampling
Clusters indexed vectors with K-Means to identify boundary items furthest from cluster centroids (`distance_to_centroid`) for human/admin labeling.

* **Request Body** (`application/json`, optional):
  ```json
  {
    "sample_size": 10,
    "k_clusters": 5
  }
  ```
* **Response** (`200`):
  ```json
  {
    "status": "success",
    "collection_id": "apparel_catalog",
    "sample_size": 2,
    "samples": [
      {
        "item_id": "sku_shoe_04_teal",
        "group_id": "sku_shoe_04",
        "distance_to_centroid": 0.6841,
        "metadata": { "category": "footwear" }
      }
    ]
  }
  ```

#### `POST /collections/{collection_id}/active-learning/fine-tune` — Train Domain Adapter
Schedules asynchronous background fine-tuning of the collection's isolated `DomainAdapter` (`adapter.pt`) while keeping the base embedding model frozen. Rejected with `400` if the collection uses an image-only provider (`supports_text=false`).

* **Status**: `202 Accepted`
* **Request Body** (`application/json`):
  ```json
  {
    "training_pairs": [
      { "item_id": "sku_shoe_04_teal", "text": "teal trail running sneaker" }
    ],
    "epochs": 10,
    "learning_rate": 0.01
  }
  ```
* **Response** (`202`):
  ```json
  {
    "status": "accepted",
    "collection_id": "apparel_catalog",
    "message": "Fine-tuning job accepted and scheduled in background.",
    "training_pairs_count": 1
  }
  ```

---

### System & Observability

#### `GET /models` — List Registered Models & Enrichers
Returns all registered `EmbeddingProvider` and `VisionEnricher` plugins, dimensions, `supports_text` flags, load status, and enricher availability.

* **Response** (`200`):
  ```json
  {
    "status": "success",
    "default_embedding_model": "openai/clip-vit-base-patch32",
    "models": [
      {
        "model_id": "openai/clip-vit-base-patch32",
        "kind": "embedding",
        "dimension": 512,
        "supports_text": true,
        "loaded": true,
        "is_default": true,
        "trust_remote_code": false
      },
      {
        "model_id": "facebook/dinov2-small",
        "kind": "embedding",
        "dimension": 384,
        "supports_text": false,
        "loaded": false,
        "is_default": false,
        "trust_remote_code": false
      },
      {
        "model_id": "cactus-compute/mirage-22m",
        "kind": "vision_enricher",
        "loaded": false,
        "is_default": false,
        "trust_remote_code": false,
        "available": false,
        "unavailable_reason": "Optional Mirage runtime package 'cactus' is not installed."
      }
    ]
  }
  ```

#### `GET /health` — Service Health & Hardware Device
* **Response** (`200`):
  ```json
  {
    "status": "healthy",
    "device": "mps",
    "model_ready": true,
    "model_version": "openai/clip-vit-base-patch32",
    "collections_count": 1,
    "items_indexed": 120
  }
  ```

#### `GET /metrics` — Prometheus Metrics
Returns `text/plain; version=0.0.4; charset=utf-8` metrics including:
* `vision_transfer_requests_total` (`interface`, `operation`, `status`)
* `vision_transfer_failures_total` (`operation`, `error_type`)
* `vision_transfer_ingestion_failures_total` (`collection_id`, `error_type`)
* `vision_transfer_training_failures_total` (`collection_id`, `error_type`)
* `vision_transfer_request_latency_seconds`
* `vision_transfer_search_latency_seconds`
* `vision_transfer_embedding_latency_seconds`
* `vision_transfer_faiss_latency_seconds`
* `vision_transfer_training_duration_seconds`
* `vision_transfer_model_load_duration_seconds`
* `vision_transfer_collection_items`, `vision_transfer_model_readiness`, `vision_transfer_adapter_readiness`

---

## Metadata Filter Reference

Filter objects passed in `filter` (REST) or `metadata_filter` (MCP) evaluate `AND` across top-level keys:

| Form | Meaning | Example |
| :--- | :--- | :--- |
| Scalar equality | `metadata[key] == value` (or membership if `metadata[key]` is a list) | `{"category": "footwear"}` |
| `$eq` / `==` | Exact equality | `{"brand": {"$eq": "acme"}}` |
| `$ne` / `!=` | Inequality | `{"status": {"$ne": "archived"}}` |
| `$gt` / `>` | Greater than | `{"rating": {"$gt": 4.0}}` |
| `$gte` / `>=` | Greater than or equal | `{"price": {"$gte": 50}}` |
| `$lt` / `<` | Less than | `{"price": {"$lt": 200}}` |
| `$lte` / `<=` | Less than or equal | `{"price": {"$lte": 120}}` |
| `$in` / `in` | Value (or any list element) is in target array | `{"color": {"$in": ["red", "blue"]}}` |
| `$contains` / `contains` | Target is in list or substring is in string | `{"tags": {"$contains": "running"}}` |

---

## MCP Server Tools

Launch with `./run.sh mcp` (or `python mcp_server.py`). All tools return JSON-formatted strings.

| Tool | Parameters | Description |
| :--- | :--- | :--- |
| `list_models` | *(none)* | Lists registered `EmbeddingProvider` and `VisionEnricher` entries, capabilities, and load status. |
| `create_collection` | `collection_id`, `description?`, `metadata?`, `embedding_model_id?`, `vision_enricher_id?` | Creates a collection bound to the specified embedding model and optional vision enricher. |
| `list_collections` | *(none)* | Lists all collections with item counts, bindings, and `supports_text` capability. |
| `ingest_items` | `collection_id`, `items` (`[{item_id, image_path\|image_url, group_id?, metadata?}]`) | Batch ingests items, runs best-effort enrichment, and reports `failed_items` and `warnings`. |
| `semantic_text_search` | `collection_id`, `query_text`, `top_k=5`, `group_by=false`, `metadata_filter?` | Natural-language search; returns `unsupported_modality` error for image-only collections. |
| `visual_search` | `collection_id`, `image_path?`, `image_url?`, `top_k=5`, `group_by=false`, `metadata_filter?` | Image search from a local path or public URL (provide exactly one). |

---

## Error Status Codes

| HTTP Status | Meaning |
| :--- | :--- |
| `400 Bad Request` | Invalid `collection_id`, missing/ambiguous query inputs, `top_k < 1`, invalid JSON/filter, unsupported modality (e.g., text search on DINOv2), or unavailable enricher. |
| `404 Not Found` | `collection_id` does not exist. |
| `409 Conflict` | Attempted to change `embedding_model_id` via `PATCH /collections/{id}` on a non-empty collection. |
| `500 Internal Server Error` | Unexpected embedding, FAISS search, or clustering failure. |
| `503 Service Unavailable` | Embedding model weights are not ready (`ModelNotReadyError`). |

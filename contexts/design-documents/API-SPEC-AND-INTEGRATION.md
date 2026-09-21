# Vision Transfer: API Specification & Backend Integration Guide

This guide provides concrete API contracts, data schemas, and integration code examples for connecting any backend (e.g., Node.js, Python, Go) to the **Vision Transfer** visual search extension.

---

## 1. Quick Start / Integration Workflow

```mermaid
sequenceDiagram
    autonumber
    participant App as Primary Backend (Node/Python)
    participant VT as Vision Transfer Service
    participant CDN as Image CDN / S3

    Note over App,VT: Setup Collection
    App->>VT: POST /collections { "collection_id": "store_catalog" }
    VT-->>App: 201 Created

    Note over App,VT: Catalog Ingestion
    App->>VT: POST /collections/store_catalog/items (JSON with CDN URLs)
    VT->>CDN: Fetch images in parallel
    VT->>VT: Generate CLIP embeddings & update FAISS + SQLite
    VT-->>App: 200 OK { "ingested_count": 50 }

    Note over App,VT: Visual / Text Search
    App->>VT: POST /collections/store_catalog/search (file OR query_text)
    VT->>VT: Embed query & perform FAISS Nearest Neighbor search
    VT-->>App: 200 OK [ { "item_id": "sku_101", "similarity_score": 0.89, ... } ]
```

---

## 2. API Endpoints

### 2.1. Collections

#### Create Collection
Creates an isolated namespace with its own FAISS index and metadata store.
```http
POST /collections
Content-Type: application/json

{
  "collection_id": "apparel_v1",
  "description": "Footwear and accessories",
  "metadata": {
    "tenant_id": "merchant_99"
  }
}
```
**Response (201 Created)**:
```json
{
  "status": "success",
  "collection_id": "apparel_v1",
  "message": "Collection created successfully."
}
```

#### List Collections
```http
GET /collections
```
**Response (200 OK)**:
```json
{
  "status": "success",
  "collections": [
    {
      "collection_id": "apparel_v1",
      "total_items": 1250,
      "device": "mps",
      "persisted": true
    }
  ]
}
```

#### Delete Collection
Removes the in-memory index and deletes the persisted directory on disk.
```http
DELETE /collections/{collection_id}
```

---

### 2.2. Ingestion

#### Remote URL Ingestion (Recommended for E-Commerce Backends)
Allows upstream backends to index catalog images stored on S3/GCS/Cloudinary without uploading raw image binaries across the network.
```http
POST /collections/{collection_id}/items
Content-Type: application/json

{
  "items": [
    {
      "item_id": "sku_shoe_red_01",
      "group_id": "prod_trail_runner",
      "image_url": "https://cdn.example.com/products/shoes/red_01.jpg",
      "metadata": {
        "title": "Aero Trail Runner Red",
        "category": "footwear",
        "price": 119.99,
        "color": "red"
      }
    },
    {
      "item_id": "sku_shoe_blue_02",
      "group_id": "prod_trail_runner",
      "image_url": "https://cdn.example.com/products/shoes/blue_02.jpg",
      "metadata": {
        "title": "Aero Trail Runner Blue",
        "category": "footwear",
        "price": 119.99,
        "color": "blue"
      }
    }
  ]
}
```
**Response (200 OK)**:
```json
{
  "status": "success",
  "collection_id": "apparel_v1",
  "ingested_count": 2,
  "total_collection_items": 1252
}
```

#### Direct Binary Upload (Multipart Form-Data)
Useful for local file uploads, admin portals, or mobile clients.
```http
POST /collections/{collection_id}/items/upload
Content-Type: multipart/form-data

files: [binary file 1, binary file 2]
item_ids: ["sku_101", "sku_102"]
group_id: "prod_group_55"
metadata: '{"category": "jackets"}'
```

---

### 2.3. Search & Retrieval

#### Search by Inspiration Image
```http
POST /collections/{collection_id}/search
Content-Type: multipart/form-data

file: [binary image]
top_k: 5
group_by: false
filter: '{"category": "footwear"}'
```

#### Search by Natural Language Prompt
```http
POST /collections/{collection_id}/search
Content-Type: application/json

{
  "query_text": "minimalist waterproof leather boot",
  "top_k": 5,
  "group_by": true,
  "filter": {
    "category": "footwear"
  }
}
```

**Response (200 OK)**:
```json
{
  "status": "success",
  "collection_id": "apparel_v1",
  "query_modality": "text",
  "total_results": 2,
  "results": [
    {
      "item_id": "sku_boot_black_09",
      "group_id": "prod_chelsea_boot",
      "similarity_score": 0.884,
      "metadata": {
        "title": "Nordic Leather Chelsea Boot",
        "category": "footwear",
        "price": 175.00
      }
    },
    {
      "item_id": "sku_boot_brown_12",
      "group_id": "prod_hiking_boot",
      "similarity_score": 0.823,
      "metadata": {
        "title": "Alpine Waterproof Boot",
        "category": "footwear",
        "price": 195.00
      }
    }
  ]
}
```

---

### 2.4. Active Learning & Adaptation

#### 1. Uncertainty Sampling
Identifies boundary items in the collection that the model is least certain about.
```http
POST /collections/{collection_id}/active-learning/sample
Content-Type: application/json

{
  "sample_size": 10
}
```
**Response (200 OK)**:
```json
{
  "status": "success",
  "sample_count": 10,
  "items": [
    {
      "item_id": "sku_shoe_hybrid_01",
      "distance_to_cluster_center": 0.542,
      "metadata": {
        "title": "Casual Sneaker Oxford Hybrid"
      }
    }
  ]
}
```

#### 2. Supervised Fine-Tuning
Submits reviewed feedback pairs to fine-tune the collection-specific domain adapter.
```http
POST /collections/{collection_id}/active-learning/fine-tune
Content-Type: application/json

{
  "pairs": [
    {
      "item_id": "sku_shoe_hybrid_01",
      "label_text": "smart casual leather oxford sneaker hybrid"
    }
  ],
  "learning_rate": 5e-5,
  "epochs": 3
}
```
**Response (202 Accepted)**:
```json
{
  "status": "accepted",
  "message": "Fine-tuning job scheduled in background."
}
```

---

## 3. Host Backend Code Snippets

### Node.js / Express Client Example
```javascript
import axios from 'axios';
import FormData from 'form-data';
import fs from 'fs';

const VISION_API = 'http://localhost:8000';

// 1. Ingest Catalog Items from S3
async function indexProducts(products) {
  const items = products.map(p => ({
    item_id: p.sku,
    group_id: p.productId,
    image_url: p.mainImageUrl,
    metadata: { title: p.title, price: p.price, category: p.category }
  }));

  const res = await axios.post(`${VISION_API}/collections/ecommerce/items`, { items });
  console.log(`Indexed: ${res.data.ingested_count} items`);
}

// 2. Visual Search using uploaded image
async function searchByImage(imageBuffer, filename) {
  const form = new FormData();
  form.append('file', imageBuffer, filename);
  form.append('top_k', 5);
  form.append('group_by', 'true');

  const res = await axios.post(`${VISION_API}/collections/ecommerce/search`, form, {
    headers: form.getHeaders()
  });

  return res.data.results;
}

// 3. Semantic Natural Language Search
async function searchByText(textPrompt) {
  const res = await axios.post(`${VISION_API}/collections/ecommerce/search`, {
    query_text: textPrompt,
    top_k: 5
  });

  return res.data.results;
}
```

### Python / Requests Client Example
```python
import requests

VISION_API = "http://localhost:8000"

# 1. Search with image file
def search_inspiration(image_path: str, top_k: int = 5):
    with open(image_path, "rb") as f:
        res = requests.post(
            f"{VISION_API}/collections/art_gallery/search",
            files={"file": f},
            data={"top_k": top_k, "group_by": "true"}  # Groups by artist_id
        )
    return res.json()["results"]

# 2. Search with text prompt
def search_style(query_text: str, category: str = None):
    payload = {"query_text": query_text, "top_k": 10}
    if category:
        payload["filter"] = {"category": category}
        
    res = requests.post(f"{VISION_API}/collections/ecommerce/search", json=payload)
    return res.json()["results"]
```

---

## 4. Model Context Protocol (MCP) Integration for AI Agents

The platform includes an MCP server (`mcp/server.py`) enabling LLM agents (Claude Code, Cursor, Antigravity, or custom LangChain/LlamaIndex agents) to discover and interact with visual collections directly.

### 4.1. Configuration in Agent Tools (`mcp.json` / `claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "vision-transfer": {
      "command": "python",
      "args": ["-m", "mcp_server"],
      "cwd": "/path/to/vision-transfer",
      "env": {
        "STORAGE_PATH": "./storage"
      }
    }
  }
}
```

### 4.2. Available Agent Tools

| Tool | Input Schema | Purpose |
| :--- | :--- | :--- |
| `visual_search` | `collection_id: str, image_source: str, top_k: int, group_by: bool` | Finds visually matching items given an image file path or URL. |
| `semantic_text_search` | `collection_id: str, query_text: str, top_k: int, filter: dict` | Zero-shot visual discovery using natural language prompts. |
| `ingest_items` | `collection_id: str, items: list[dict]` | Registers items and remote/local images into a collection. |
| `list_collections` | None | Returns summary stats on all active catalogs. |
| `active_learning_sample` | `collection_id: str, sample_size: int` | Identifies low-confidence boundary cases for agent or human evaluation. |

### 4.3. Agent Interaction Example

When an AI shopping assistant receives a user prompt:
> *"Find me shoes in our catalog that match this moodboard image: /tmp/moodboard.png with brand 'AeroRun'"*

The agent can autonomously invoke:
```json
{
  "tool": "visual_search",
  "arguments": {
    "collection_id": "ecommerce_apparel",
    "image_source": "/tmp/moodboard.png",
    "top_k": 3
  }
}
```
And synthesize the returned matches with similarity scores directly into the conversation.


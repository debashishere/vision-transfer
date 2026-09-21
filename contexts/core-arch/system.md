# Vision Transfer: Core Architectural Patterns & Runtime Guide

This document explains the core technical decisions, patterns, and operational behaviors of the **Vision Transfer** platform.

---

## 1. The Singleton Inference Engine (`core/engine.py`)
- **Pattern**: Loading a deep vision-language model (CLIP ViT-B/32) allocates ~350MB of memory and takes 1–3 seconds. Initializing this within request handlers would introduce unacceptable latency.
- **Implementation**: The model is loaded once as a process-level singleton inside FastAPI's `lifespan` context manager. All incoming search and ingestion requests share this initialized model instance, achieving sub-15ms inference on Apple Silicon MPS or CUDA.
- **Hardware Agnosticism**: On startup, `InferenceEngine` automatically inspects the PyTorch environment:
  1. Checks `torch.backends.mps.is_available()` (Apple Silicon M-series).
  2. Checks `torch.cuda.is_available()` (NVIDIA GPUs).
  3. Falls back to `cpu` if neither is present.

---

## 2. Collection Isolation & Snapshot Persistence (`core/collection_manager.py`)
- **Namespacing**: To support multiple catalogs, clients, or domains (e.g. e-commerce apparel vs. art concierge), indexes are partitioned into collections.
- **Durability Pattern**: Rather than keeping FAISS solely in volatile RAM:
  - FAISS indices are serialized to disk using `faiss.write_index(...)`.
  - Item IDs, group keys, and metadata payloads are persisted in an embedded SQLite database (`metadata.db`) co-located with the index snapshot.
- **Cold Boot Recovery**: On startup, the service discovers existing collection directories under `storage/collections/`, restoring index state in milliseconds without re-computing image embeddings.

---

## 3. Dual-Modal Semantic Projection (Vision & Language)
- **Mathematical Foundation**: OpenCLIP ViT-B/32 projects both image patches and tokenized text sequences into the identical 512-dimensional vector space.
- **Inner Product & L2 Normalization**:
  - All output embeddings are immediately L2-normalized: $\|v\|_2 = 1.0$.
  - FAISS uses `IndexFlatIP` (Inner Product).
  - Because $\|u\|_2 = \|v\|_2 = 1.0$, the inner product $u \cdot v$ is mathematically identical to Cosine Similarity:
    $$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = u \cdot v$$
- **Dual Query Routing**: A query can supply either an image or a text string. The engine routes the input to `embed_image` or `embed_text`, querying the exact same collection FAISS index.

---

## 4. Temporary Streaming & Memory Management
- **Streaming Uploads**: Direct binary file uploads are spooled to a temporary directory via `tempfile.mkdtemp()`.
- **Guaranteed Cleanup**: All file-processing operations are wrapped in `try ... finally` blocks executing `shutil.rmtree(temp_dir, ignore_errors=True)`. This guarantees zero disk leaks and prevents SSD or memory saturation during bulk uploads.

---

## 5. Domain-Safe Active Learning with Adapters
- **Uncertainty Sampling**: Uses K-Means clustering over unlabelled item vectors to locate points furthest from cluster centers (boundary / ambiguous samples) that have high informational value.
- **Adapter Isolation**: Fine-tuning does not overwrite base CLIP weights. Instead, it adjusts collection-specific linear projection heads or LoRA adapters. This guarantees that fine-tuning a shoe catalog will never degrade visual accuracy in a furniture or art catalog.
- **Background Execution**: Active learning cycles run via asynchronous background tasks, leaving the search and query endpoints non-blocking and highly responsive.
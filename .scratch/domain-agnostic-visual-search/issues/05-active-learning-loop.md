# 05: Active Learning Loop (Uncertainty Sampling & Adapter Fine-Tuning)

**What to build:** Two-stage active learning pipeline per collection. Stage 1 identifies low-confidence boundary items using K-Means clustering over collection embeddings. Stage 2 accepts supervised label/pair feedback and trains an isolated collection projection adapter in the background without modifying base model weights or blocking search requests.

**Blocked by:** 04: Dual-Modal Search with Group Rollup & Metadata Filtering

**Status:** completed

- [x] Uncertainty sampling endpoint (`POST /collections/{id}/active-learning/sample`) clusters collection vectors via K-Means and returns items furthest from cluster centroids
- [x] Supervised fine-tuning endpoint (`POST /collections/{id}/active-learning/fine-tune`) accepts confirmed training pairs (image/item and descriptive text label)
- [x] Fine-tuning trains a lightweight collection-specific linear projection adapter or parameter-efficient layer, leaving the global base CLIP weights frozen
- [x] Active learning runs as an asynchronous background task with thread locks, returning 202 Accepted immediately
- [x] Concurrent search queries continue executing with low latency during background training without GPU resource collisions
- [x] Fine-tuned adapter weights are saved to disk under the collection's storage directory and loaded for subsequent searches
- [x] Tests verify that sampling identifies boundary cases and that training updates the collection projection without crashing or stalling API requests

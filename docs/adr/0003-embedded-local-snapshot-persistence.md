# 0003. Embedded Local Snapshot Persistence

## Context
Re-computing CLIP embeddings across large item catalogs (e.g. 10,000+ e-commerce SKUs) on service startup takes minutes to hours. The system needs reliable persistence across restarts without imposing external infrastructure dependencies like managed vector DBs or secondary databases on consumers.

## Decision
Implement embedded local snapshot persistence. Each collection's FAISS index is serialized to disk via `faiss.write_index`, and its parallel vector-to-entity mapping and JSON metadata are stored locally (SQLite/JSONL). The service automatically restores collections from disk on boot and provides automated/on-demand index flush.

## Rationale
Embedded persistence keeps the service truly standalone and zero-dependency, allows cold-start recovery in milliseconds, and avoids heavy re-embedding operations without the operational cost of managing external database infrastructure.

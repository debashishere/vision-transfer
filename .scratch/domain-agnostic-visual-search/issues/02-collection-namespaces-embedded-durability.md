# 02: Collection Namespaces & Embedded Snapshot Durability

**What to build:** First-class collection management providing isolated vector index spaces and embedded metadata storage per catalog. Each collection maintains its own in-memory FAISS index and local SQLite database, with automatic on-disk snapshotting and seamless recovery on service boot.

**Blocked by:** 01: Core Dual-Modal Inference Engine & Hardware Detection

**Status:** completed

- [x] Endpoints for creating (`POST /collections`), listing (`GET /collections`), and purging (`DELETE /collections/{id}`) collections
- [x] Each collection encapsulates an independent FAISS `IndexFlatIP` and an isolated embedded SQLite metadata store
- [x] Collections write binary index files (`faiss.write_index`) and database files to disk under a dedicated storage directory
- [x] On startup, the service auto-discovers and re-hydrates all persisted collections from disk in milliseconds without re-computing image vectors
- [x] Deleting a collection safely purges its in-memory index, closes database locks, and removes on-disk assets
- [x] Integration tests verify that created collections survive a simulated service restart and retain indexed counts


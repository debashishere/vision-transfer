import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import faiss
import numpy as np

from core.model_registry import UnknownModelError, model_registry
from core.observability import emit_event, observe_histogram, set_gauge


COLLECTION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


class CollectionModelConflictError(Exception):
    """Raised when attempting to change the bound embedding model of a populated collection."""


def matches_filter(metadata: Dict[str, Any], filter_dict: Optional[Dict[str, Any]]) -> bool:
    """Return True if an item's metadata satisfies all filter_dict conditions."""
    if not filter_dict:
        return True
    for key, condition in filter_dict.items():
        if key not in metadata:
            return False
        value = metadata[key]
        if isinstance(condition, dict):
            for op, target in condition.items():
                try:
                    if op in ("$lte", "<="):
                        matched = value <= target
                    elif op in ("$gte", ">="):
                        matched = value >= target
                    elif op in ("$lt", "<"):
                        matched = value < target
                    elif op in ("$gt", ">"):
                        matched = value > target
                    elif op in ("$ne", "!="):
                        matched = value != target
                    elif op in ("$eq", "=="):
                        matched = value == target
                    elif op in ("$in", "in"):
                        if not isinstance(target, (list, tuple, set, frozenset)):
                            return False
                        if isinstance(value, (list, tuple, set, frozenset)):
                            matched = any(item in target for item in value)
                        else:
                            matched = value in target
                    elif op in ("$contains", "contains"):
                        if isinstance(value, (list, tuple, set, frozenset)):
                            matched = target in value
                        elif isinstance(value, str) and isinstance(target, str):
                            matched = target in value
                        else:
                            matched = False
                    else:
                        return False
                except TypeError:
                    return False
                if not matched:
                    return False
        elif isinstance(value, list) and not isinstance(condition, list):
            if condition not in value:
                return False
        elif value != condition:
            return False
    return True


class CollectionInstance:
    """Encapsulates an isolated FAISS index and SQLite metadata store for a collection."""

    def __init__(
        self,
        collection_id: str,
        storage_path: Path,
        dimension: int = 512,
        embedding_model_id: Optional[str] = None,
        vision_enricher_id: Optional[str] = None,
    ):
        self.collection_id = collection_id
        self.storage_path = Path(storage_path)
        self.dimension = int(dimension)
        self.embedding_model_id = embedding_model_id or model_registry.default_model_id
        self.vision_enricher_id = vision_enricher_id
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.db_path = self.storage_path / "metadata.db"
        self.index_path = self.storage_path / "index.faiss"
        self.adapter_path = self.storage_path / "adapter.pt"
        self.thumbnails_dir = self.storage_path / "thumbnails"
        self.adapter = None
        self._lock = threading.RLock()

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_sqlite_schema()

        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            if self.index.d != self.dimension:
                self.conn.close()
                raise ValueError(
                    f"Persisted FAISS index dimension {self.index.d} does not match expected {self.dimension}."
                )
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.save_snapshot()

        if self.adapter_path.exists():
            from service.domain_adapter import DomainAdapter
            try:
                self.adapter = DomainAdapter.load(self.adapter_path, dimension=self.dimension)
                set_gauge(
                    "vision_transfer_adapter_readiness",
                    1.0,
                    labels={"collection_id": self.collection_id},
                )
                emit_event(
                    "adapter_loaded",
                    count_as_request=False,
                    collection_id=self.collection_id,
                    adapter_version=self.adapter_version,
                )
            except Exception as exc:
                set_gauge(
                    "vision_transfer_adapter_readiness",
                    0.0,
                    labels={"collection_id": self.collection_id},
                )
                emit_event(
                    "adapter_load_failed",
                    count_as_request=False,
                    collection_id=self.collection_id,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                raise
        else:
            set_gauge(
                "vision_transfer_adapter_readiness",
                0.0,
                labels={"collection_id": self.collection_id},
            )

        set_gauge(
            "vision_transfer_collection_items",
            self.total_items,
            labels={"collection_id": self.collection_id},
        )

    def _init_sqlite_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS items (
                    vector_id INTEGER PRIMARY KEY,
                    item_id TEXT NOT NULL UNIQUE,
                    group_id TEXT,
                    metadata_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            self.conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_items_item_id ON items(item_id);"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_items_group_id ON items(group_id);"
            )

    @property
    def total_items(self) -> int:
        with self._lock:
            return self.index.ntotal

    def _fetch_rows_by_vector_ids(self, vector_ids: Sequence[int]) -> Dict[int, tuple]:
        if not vector_ids:
            return {}
        row_map: Dict[int, tuple] = {}
        cursor = self.conn.cursor()
        chunk_size = 500
        for offset in range(0, len(vector_ids), chunk_size):
            chunk = list(vector_ids[offset : offset + chunk_size])
            placeholders = ",".join("?" for _ in chunk)
            cursor.execute(
                f"SELECT vector_id, item_id, group_id, metadata_json FROM items WHERE vector_id IN ({placeholders})",
                chunk,
            )
            for row in cursor.fetchall():
                row_map[row[0]] = row
        return row_map

    def add_items(
        self,
        vectors: np.ndarray,
        item_ids: List[str],
        group_ids: Optional[List[Optional[str]]] = None,
        metadatas: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> int:
        """Adds normalized vectors and item metadata records to FAISS and SQLite atomically."""
        if len(vectors) != len(item_ids):
            raise ValueError(
                f"Mismatch: received {len(vectors)} vectors for {len(item_ids)} item IDs."
            )
        if len(vectors) == 0:
            return 0
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("Duplicate item_ids provided within a single batch.")

        vectors_np = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors_np.ndim != 2 or vectors_np.shape[1] != self.dimension:
            actual_dim = vectors_np.shape[1] if vectors_np.ndim == 2 else vectors_np.shape
            raise ValueError(
                f"Expected 2D vectors with dimension {self.dimension}, got {actual_dim}."
            )
        if not np.all(np.isfinite(vectors_np)):
            raise ValueError("Vectors must contain finite numeric values.")

        with self._lock:
            start_vector_id = self.index.ntotal
            records = []
            for i, item_id in enumerate(item_ids):
                vec_id = start_vector_id + i
                grp_id = group_ids[i] if group_ids and i < len(group_ids) else None
                meta_json = (
                    json.dumps(metadatas[i])
                    if metadatas and i < len(metadatas) and metadatas[i] is not None
                    else None
                )
                records.append((vec_id, item_id, grp_id, meta_json))

            added_to_faiss = False
            try:
                self.conn.execute("BEGIN")
                self.conn.executemany(
                    "INSERT INTO items (vector_id, item_id, group_id, metadata_json) VALUES (?, ?, ?, ?);",
                    records,
                )

                faiss_start = time.perf_counter()
                self.index.add(vectors_np)
                added_to_faiss = True
                observe_histogram(
                    "vision_transfer_faiss_latency_seconds",
                    time.perf_counter() - faiss_start,
                    labels={"collection_id": self.collection_id, "operation": "add"},
                )
                self.save_snapshot()
            except Exception:
                self.conn.rollback()
                if added_to_faiss:
                    rollback_ids = np.arange(
                        start_vector_id,
                        start_vector_id + len(item_ids),
                        dtype=np.int64,
                    )
                    self.index.remove_ids(rollback_ids)
                set_gauge(
                    "vision_transfer_collection_items",
                    self.index.ntotal,
                    labels={"collection_id": self.collection_id},
                )
                raise

            set_gauge(
                "vision_transfer_collection_items",
                self.total_items,
                labels={"collection_id": self.collection_id},
            )
            return len(item_ids)

    def save_snapshot(self) -> None:
        """Serializes the in-memory FAISS index to disk and flushes SQLite transactions."""
        start = time.perf_counter()
        with self._lock:
            try:
                faiss.write_index(self.index, str(self.index_path))
                self.conn.commit()
                elapsed = time.perf_counter() - start
                observe_histogram(
                    "vision_transfer_faiss_latency_seconds",
                    elapsed,
                    labels={"collection_id": self.collection_id, "operation": "snapshot"},
                )
                emit_event(
                    "snapshot_written",
                    count_as_request=False,
                    collection_id=self.collection_id,
                    adapter_version=self.adapter_version,
                    duration_ms=elapsed * 1000,
                    result_count=self.total_items,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - start
                emit_event(
                    "snapshot_write_failed",
                    count_as_request=False,
                    collection_id=self.collection_id,
                    adapter_version=self.adapter_version,
                    duration_ms=elapsed * 1000,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                raise

    @property
    def has_adapter(self) -> bool:
        return self.adapter is not None

    @property
    def adapter_version(self) -> str:
        adapter = getattr(self, "adapter", None)
        if adapter is None:
            return "none"
        try:
            if self.adapter_path.exists():
                return f"adapter-{int(self.adapter_path.stat().st_mtime)}"
        except OSError:
            pass
        return "adapter-v1"

    def save_adapter(self, adapter: Any) -> None:
        start = time.perf_counter()
        with self._lock:
            try:
                adapter.save(self.adapter_path)
            except Exception as exc:
                set_gauge(
                    "vision_transfer_adapter_readiness",
                    1.0 if self.adapter is not None else 0.0,
                    labels={"collection_id": self.collection_id},
                )
                emit_event(
                    "adapter_save_failed",
                    count_as_request=False,
                    collection_id=self.collection_id,
                    adapter_version=self.adapter_version,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise
            self.adapter = adapter
            set_gauge(
                "vision_transfer_adapter_readiness",
                1.0,
                labels={"collection_id": self.collection_id},
            )
            emit_event(
                "adapter_saved",
                count_as_request=False,
                collection_id=self.collection_id,
                adapter_version=self.adapter_version,
                duration_ms=(time.perf_counter() - start) * 1000,
            )

    def apply_adapter(self, vector: np.ndarray) -> np.ndarray:
        with self._lock:
            if self.adapter is None:
                return vector
            device = next(self.adapter.parameters()).device
            with torch.no_grad():
                t = torch.tensor(vector, dtype=torch.float32).to(device)
                projected = self.adapter(t)
                return projected.cpu().numpy()

    def get_item_vector(self, item_id: str) -> Optional[np.ndarray]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT vector_id FROM items WHERE item_id = ?", (item_id,))
            row = cursor.fetchone()
            if not row:
                return None
            vec_id = row[0]
            return self.index.reconstruct(int(vec_id))

    def thumbnail_path_for(self, item_id: str) -> Path:
        digest = hashlib.sha256(str(item_id).encode("utf-8")).hexdigest()[:24]
        return self.thumbnails_dir / f"{digest}.webp"

    def save_thumbnail(self, item_id: str, image: Any) -> Optional[Path]:
        """Persist a bounded WebP preview thumbnail for UI display (best-effort)."""
        try:
            self.thumbnails_dir.mkdir(parents=True, exist_ok=True)
            thumb = image.copy()
            thumb.thumbnail((480, 480))
            out_path = self.thumbnail_path_for(item_id)
            thumb.save(out_path, format="WEBP", quality=85)
            return out_path
        except Exception:
            return None

    def get_thumbnail_path(self, item_id: str) -> Optional[Path]:
        path = self.thumbnail_path_for(item_id)
        return path if path.is_file() else None

    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                "SELECT item_id, group_id, metadata_json, created_at FROM items WHERE item_id = ?",
                (item_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            iid, gid, meta_json, created_at = row
            return {
                "item_id": iid,
                "group_id": gid,
                "metadata": json.loads(meta_json) if meta_json else {},
                "created_at": created_at,
                "has_thumbnail": self.get_thumbnail_path(iid) is not None,
            }

    def list_items(
        self,
        limit: int = 50,
        offset: int = 0,
        group_id: Optional[str] = None,
        query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Returns paginated item records from SQLite for catalog browsing."""
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        where_clauses: List[str] = []
        params: List[Any] = []
        if group_id:
            where_clauses.append("group_id = ?")
            params.append(group_id)
        if query:
            like = f"%{query.strip()}%"
            where_clauses.append("(item_id LIKE ? OR COALESCE(group_id, '') LIKE ? OR COALESCE(metadata_json, '') LIKE ?)")
            params.extend([like, like, like])
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(f"SELECT COUNT(*) FROM items {where_sql}", params)
            total = int(cursor.fetchone()[0])
            cursor.execute(
                f"SELECT item_id, group_id, metadata_json, created_at FROM items {where_sql} "
                "ORDER BY vector_id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            )
            rows = cursor.fetchall()

        items = []
        for iid, gid, meta_json, created_at in rows:
            items.append(
                {
                    "item_id": iid,
                    "group_id": gid,
                    "metadata": json.loads(meta_json) if meta_json else {},
                    "created_at": created_at,
                    "has_thumbnail": self.get_thumbnail_path(iid) is not None,
                }
            )
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        group_by: bool = False,
        filter_dict: Optional[Dict[str, Any]] = None,
        use_adapter: bool = True,
    ) -> List[Dict[str, Any]]:
        """Searches the collection using a normalized query vector."""
        if filter_dict is not None and not isinstance(filter_dict, dict):
            raise ValueError("Filter expression must be a JSON object.")
        if top_k <= 0:
            return []

        with self._lock:
            if self.index.ntotal == 0:
                return []

            if use_adapter and self.has_adapter:
                query_vector = self.apply_adapter(query_vector)

            query_np = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)

            # Progressive widening: start at top_k, double until we have enough or exhaust the index
            needs_overfetch = group_by or filter_dict
            fetch_k = top_k if not needs_overfetch else min(self.index.ntotal, max(top_k * 5, 20))
            faiss_elapsed = 0.0

            while True:
                actual_k = min(fetch_k, self.index.ntotal)
                faiss_start = time.perf_counter()
                scores, indices = self.index.search(query_np, actual_k)
                faiss_elapsed += time.perf_counter() - faiss_start

                scores_list = scores[0].tolist()
                indices_list = indices[0].tolist()

                valid_pairs = [(idx, score) for idx, score in zip(indices_list, scores_list) if idx != -1]
                if not valid_pairs:
                    observe_histogram(
                        "vision_transfer_faiss_latency_seconds",
                        faiss_elapsed,
                        labels={"collection_id": self.collection_id, "operation": "search"},
                    )
                    return []

                vector_ids = [idx for idx, _ in valid_pairs]
                row_map = self._fetch_rows_by_vector_ids(vector_ids)

                results = []
                seen_groups = set()

                for vec_id, score in valid_pairs:
                    row = row_map.get(vec_id)
                    if not row:
                        continue

                    _, item_id, group_id, meta_json = row
                    metadata = json.loads(meta_json) if meta_json else {}

                    if filter_dict and not matches_filter(metadata, filter_dict):
                        continue

                    if group_by and group_id:
                        if group_id in seen_groups:
                            continue
                        seen_groups.add(group_id)

                    results.append({
                        "item_id": item_id,
                        "group_id": group_id,
                        "similarity_score": round(float(score), 4),
                        "metadata": metadata,
                    })

                    if len(results) >= top_k:
                        break

                if len(results) >= top_k or actual_k >= self.index.ntotal:
                    observe_histogram(
                        "vision_transfer_faiss_latency_seconds",
                        faiss_elapsed,
                        labels={"collection_id": self.collection_id, "operation": "search"},
                    )
                    return results[:top_k]

                fetch_k = min(fetch_k * 2, self.index.ntotal)

    def sample_uncertainty(self, sample_size: int = 10, k_clusters: int = 5) -> List[Dict[str, Any]]:
        """Identifies boundary items furthest from cluster centroids via K-Means."""
        with self._lock:
            if self.index.ntotal == 0:
                return []

            num_items = self.index.ntotal
            actual_k = min(k_clusters, num_items)
            actual_samples = min(sample_size, num_items)
            if actual_k <= 0 or actual_samples <= 0:
                return []

            from sklearn.cluster import KMeans
            vectors = self.index.reconstruct_n(0, num_items)
            kmeans = KMeans(n_clusters=actual_k, random_state=42, n_init="auto").fit(vectors)
            distances = kmeans.transform(vectors)
            min_distances = np.min(distances, axis=1)

            ranked_indices = np.argsort(min_distances)[::-1][:actual_samples]
            vector_ids = [int(i) for i in ranked_indices]
            row_map = self._fetch_rows_by_vector_ids(vector_ids)

            samples = []
            for vec_id in vector_ids:
                row = row_map.get(vec_id)
                if not row:
                    continue
                _, item_id, group_id, meta_json = row
                metadata = json.loads(meta_json) if meta_json else {}
                samples.append({
                    "item_id": item_id,
                    "group_id": group_id,
                    "distance_to_centroid": round(float(min_distances[vec_id]), 4),
                    "metadata": metadata,
                })
            return samples

    def rebind_embedding_model(self, embedding_model_id: str, dimension: int) -> None:
        """Rebinds an empty collection to a new embedding model and resizes its FAISS index."""
        with self._lock:
            if self.index.ntotal > 0:
                raise CollectionModelConflictError(
                    f"Cannot change embedding_model_id of collection '{self.collection_id}' after items are indexed."
                )
            new_dim = int(dimension)
            self.embedding_model_id = embedding_model_id
            if self.dimension != new_dim:
                self.dimension = new_dim
                self.index = faiss.IndexFlatIP(self.dimension)
                self.adapter = None
                if self.adapter_path.exists():
                    self.adapter_path.unlink(missing_ok=True)
                set_gauge(
                    "vision_transfer_adapter_readiness",
                    0.0,
                    labels={"collection_id": self.collection_id},
                )
            self.save_snapshot()

    def close(self) -> None:
        """Safely closes the SQLite connection."""
        with self._lock:
            self.conn.close()



class CollectionManager:
    """Manages collection lifecycles, memory instances, and disk persistence."""

    def __init__(self, storage_dir: Path | str, dimension: Optional[int] = None):
        self.storage_dir = Path(storage_dir)
        self.collections_dir = self.storage_dir / "collections"
        self.collections_dir.mkdir(parents=True, exist_ok=True)
        self._explicit_dimension = dimension is not None
        self.dimension = 512 if dimension is None else int(dimension)
        self._collections: Dict[str, CollectionInstance] = {}

    def _validate_collection_id(self, collection_id: str) -> None:
        if not collection_id or not COLLECTION_ID_PATTERN.match(collection_id):
            raise ValueError(
                f"Invalid collection_id '{collection_id}'. Must be alphanumeric, underscores, or hyphens."
            )

    def create_collection(
        self,
        collection_id: str,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        embedding_model_id: Optional[str] = None,
        vision_enricher_id: Optional[str] = None,
    ) -> CollectionInstance:
        start = time.perf_counter()
        try:
            self._validate_collection_id(collection_id)
            provider = model_registry.resolve_embedding_provider(embedding_model_id)
            resolved_model_id = provider.model_id
            resolved_enricher_id: Optional[str] = None
            if vision_enricher_id is not None:
                enricher = model_registry.resolve_vision_enricher(vision_enricher_id)
                if hasattr(enricher, "check_availability"):
                    available, reason = enricher.check_availability()
                    if not available:
                        raise ValueError(
                            f"Vision enricher '{enricher.model_id}' is unavailable: "
                            f"{reason or 'runtime dependencies or weights are missing.'}"
                        )
                resolved_enricher_id = enricher.model_id
            resolved_dimension = (
                int(provider.dimension)
                if (embedding_model_id is not None or not self._explicit_dimension)
                else self.dimension
            )

            target_dir = self.collections_dir / collection_id
            if collection_id in self._collections or target_dir.exists():
                raise ValueError(f"Collection '{collection_id}' already exists.")

            target_dir.mkdir(parents=True, exist_ok=False)
            try:
                config_data = {
                    "collection_id": collection_id,
                    "description": description or "",
                    "metadata": metadata or {},
                    "embedding_model_id": resolved_model_id,
                    "dimension": resolved_dimension,
                    "vision_enricher_id": resolved_enricher_id,
                }
                config_file = target_dir / "config.json"
                with open(config_file, "w", encoding="utf-8") as f:
                    json.dump(config_data, f, indent=2)

                instance = CollectionInstance(
                    collection_id=collection_id,
                    storage_path=target_dir,
                    dimension=resolved_dimension,
                    embedding_model_id=resolved_model_id,
                    vision_enricher_id=resolved_enricher_id,
                )
            except Exception:
                shutil.rmtree(target_dir, ignore_errors=True)
                raise

            self._collections[collection_id] = instance
            emit_event(
                "collection_created",
                collection_id=collection_id,
                adapter_version=instance.adapter_version,
                duration_ms=(time.perf_counter() - start) * 1000,
                result_count=0,
            )
            return instance
        except ValueError as exc:
            emit_event(
                "collection_create_failed",
                collection_id=collection_id,
                error_type="validation_error",
                error=str(exc),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise

    def get_collection(self, collection_id: str) -> Optional[CollectionInstance]:
        return self._collections.get(collection_id)

    def update_collection(
        self,
        collection_id: str,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        embedding_model_id: Optional[str] = None,
    ) -> Optional[CollectionInstance]:
        self._validate_collection_id(collection_id)
        instance = self._collections.get(collection_id)
        if instance is None:
            return None

        if embedding_model_id is not None and embedding_model_id != instance.embedding_model_id:
            if instance.total_items > 0:
                raise CollectionModelConflictError(
                    f"Cannot change embedding_model_id of collection '{collection_id}' after items are indexed."
                )
            provider = model_registry.resolve_embedding_provider(embedding_model_id)
            instance.rebind_embedding_model(provider.model_id, int(provider.dimension))

        config_file = instance.storage_path / "config.json"
        cfg: Dict[str, Any] = {
            "collection_id": collection_id,
            "description": "",
            "metadata": {},
        }
        if config_file.exists():
            try:
                with open(config_file, "r", encoding="utf-8") as f:
                    cfg.update(json.load(f))
            except Exception:
                pass

        if description is not None:
            cfg["description"] = description
        if metadata is not None:
            cfg["metadata"] = metadata
        cfg["embedding_model_id"] = instance.embedding_model_id
        cfg["dimension"] = instance.dimension
        cfg["vision_enricher_id"] = instance.vision_enricher_id

        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        return instance

    def delete_collection(self, collection_id: str) -> bool:
        """Safely closes connections, clears in-memory instance, and purges on-disk assets."""
        self._validate_collection_id(collection_id)
        collections_root = self.collections_dir.resolve()
        target_dir = (self.collections_dir / collection_id).resolve()
        if target_dir.parent != collections_root:
            raise ValueError(f"Invalid collection_id '{collection_id}'.")
        if collection_id not in self._collections and not target_dir.exists():
            return False

        if collection_id in self._collections:
            instance = self._collections.pop(collection_id)
            instance.close()

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)

        set_gauge("vision_transfer_collection_items", 0, labels={"collection_id": collection_id})
        set_gauge("vision_transfer_adapter_readiness", 0.0, labels={"collection_id": collection_id})
        emit_event(
            "collection_deleted",
            collection_id=collection_id,
            result_count=1,
        )
        return True


    def _build_collection_summary(self, coll_id: str, instance: CollectionInstance) -> Dict[str, Any]:
        config_file = instance.storage_path / "config.json"
        desc = ""
        meta = {}
        if config_file.exists():
            try:
                with open(config_file, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    desc = cfg.get("description", "")
                    meta = cfg.get("metadata", {})
            except Exception:
                pass

        supports_text = False
        try:
            supports_text = bool(
                model_registry.resolve_embedding_provider(instance.embedding_model_id).supports_text
            )
        except UnknownModelError:
            supports_text = False

        return {
            "collection_id": coll_id,
            "embedding_model_id": instance.embedding_model_id,
            "dimension": instance.dimension,
            "supports_text": supports_text,
            "vision_enricher_id": instance.vision_enricher_id,
            "total_items": instance.total_items,
            "description": desc,
            "metadata": meta,
            "persisted": instance.index_path.exists(),
            "has_adapter": instance.has_adapter,
            "adapter_version": instance.adapter_version,
        }

    def get_collection_summary(self, collection_id: str) -> Optional[Dict[str, Any]]:
        instance = self.get_collection(collection_id)
        if instance is None:
            return None
        return self._build_collection_summary(collection_id, instance)

    def list_collections(self) -> List[Dict[str, Any]]:
        """Returns summaries of all active and discovered collections."""
        return [
            self._build_collection_summary(coll_id, instance)
            for coll_id, instance in self._collections.items()
        ]

    def rehydrate_all(self) -> int:
        """Discovers and re-loads persisted collections from disk."""
        start = time.perf_counter()
        rehydrated = 0
        if not self.collections_dir.exists():
            return 0

        for item in self.collections_dir.iterdir():
            if item.is_dir() and item.name not in self._collections:
                coll_id = item.name
                if not COLLECTION_ID_PATTERN.match(coll_id):
                    continue

                dimension = self.dimension
                embedding_model_id = model_registry.default_model_id
                vision_enricher_id = None
                config_file = item / "config.json"
                if config_file.exists():
                    try:
                        with open(config_file, "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                            dimension = cfg.get("dimension") or self.dimension
                            embedding_model_id = (
                                cfg.get("embedding_model_id") or model_registry.default_model_id
                            )
                            vision_enricher_id = cfg.get("vision_enricher_id")
                    except Exception:
                        pass

                try:
                    instance = CollectionInstance(
                        collection_id=coll_id,
                        storage_path=item,
                        dimension=dimension,
                        embedding_model_id=embedding_model_id,
                        vision_enricher_id=vision_enricher_id,
                    )
                except Exception as exc:
                    emit_event(
                        "collection_rehydrate_failed",
                        count_as_request=False,
                        collection_id=coll_id,
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                    continue
                self._collections[coll_id] = instance
                rehydrated += 1

        emit_event(
            "collections_rehydrated",
            count_as_request=False,
            result_count=rehydrated,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return rehydrated


# Global singleton manager using default storage path
collection_manager = CollectionManager(
    storage_dir=os.environ.get("STORAGE_PATH", "./storage")
)

import json
import os
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import faiss
import numpy as np


COLLECTION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


class CollectionInstance:
    """Encapsulates an isolated FAISS index and SQLite metadata store for a collection."""

    def __init__(self, collection_id: str, storage_path: Path, dimension: int = 512):
        self.collection_id = collection_id
        self.storage_path = Path(storage_path)
        self.dimension = dimension
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.db_path = self.storage_path / "metadata.db"
        self.index_path = self.storage_path / "index.faiss"

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_sqlite_schema()

        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.save_snapshot()

        self.adapter_path = self.storage_path / "adapter.pt"
        self.adapter = None
        if self.adapter_path.exists():
            from service.domain_adapter import DomainAdapter
            self.adapter = DomainAdapter.load(self.adapter_path, dimension=self.dimension)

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
        return self.index.ntotal

    def add_items(
        self,
        vectors: np.ndarray,
        item_ids: List[str],
        group_ids: Optional[List[Optional[str]]] = None,
        metadatas: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> int:
        """Adds normalized vectors and item metadata records to FAISS and SQLite."""
        if len(vectors) != len(item_ids):
            raise ValueError(
                f"Mismatch: received {len(vectors)} vectors for {len(item_ids)} item IDs."
            )
        if len(vectors) == 0:
            return 0

        vectors_np = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors_np.shape[1] != self.dimension:
            raise ValueError(
                f"Expected vector dimension {self.dimension}, got {vectors_np.shape[1]}."
            )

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

        with self.conn:
            self.conn.executemany(
                "INSERT INTO items (vector_id, item_id, group_id, metadata_json) VALUES (?, ?, ?, ?);",
                records,
            )

        self.index.add(vectors_np)
        self.save_snapshot()
        return len(item_ids)

    def save_snapshot(self) -> None:
        """Serializes the in-memory FAISS index to disk and flushes SQLite transactions."""
        faiss.write_index(self.index, str(self.index_path))
        self.conn.commit()

    @property
    def has_adapter(self) -> bool:
        return self.adapter is not None

    def save_adapter(self, adapter: Any) -> None:
        self.adapter = adapter
        self.adapter.save(self.adapter_path)

    def apply_adapter(self, vector: np.ndarray) -> np.ndarray:
        if self.adapter is None:
            return vector
        import torch
        with torch.no_grad():
            t = torch.tensor(vector, dtype=torch.float32)
            projected = self.adapter(t)
            return projected.cpu().numpy()

    def get_item_vector(self, item_id: str) -> Optional[np.ndarray]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT vector_id FROM items WHERE item_id = ?", (item_id,))
        row = cursor.fetchone()
        if not row:
            return None
        vec_id = row[0]
        return self.index.reconstruct(int(vec_id))

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        group_by: bool = False,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Searches the collection using a normalized query vector."""
        if self.index.ntotal == 0:
            return []

        if self.has_adapter:
            query_vector = self.apply_adapter(query_vector)

        fetch_k = min(self.index.ntotal, max(top_k * 5, 20) if (group_by or filter_dict) else top_k)

        query_np = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        scores, indices = self.index.search(query_np, fetch_k)

        scores_list = scores[0].tolist()
        indices_list = indices[0].tolist()

        valid_pairs = [(idx, score) for idx, score in zip(indices_list, scores_list) if idx != -1]
        if not valid_pairs:
            return []

        vector_ids = [idx for idx, _ in valid_pairs]
        placeholders = ",".join("?" for _ in vector_ids)
        cursor = self.conn.cursor()
        cursor.execute(
            f"SELECT vector_id, item_id, group_id, metadata_json FROM items WHERE vector_id IN ({placeholders})",
            vector_ids,
        )
        row_map = {row[0]: row for row in cursor.fetchall()}

        results = []
        seen_groups = set()

        for vec_id, score in valid_pairs:
            row = row_map.get(vec_id)
            if not row:
                continue

            _, item_id, group_id, meta_json = row
            metadata = json.loads(meta_json) if meta_json else {}

            if filter_dict:
                match = True
                for k, condition in filter_dict.items():
                    if k not in metadata:
                        match = False
                        break
                    val = metadata[k]
                    if isinstance(condition, dict):
                        for op, target in condition.items():
                            try:
                                if op in ("$lte", "<="):
                                    if not (val <= target):
                                        match = False; break
                                elif op in ("$gte", ">="):
                                    if not (val >= target):
                                        match = False; break
                                elif op in ("$lt", "<"):
                                    if not (val < target):
                                        match = False; break
                                elif op in ("$gt", ">"):
                                    if not (val > target):
                                        match = False; break
                                elif op in ("$ne", "!="):
                                    if not (val != target):
                                        match = False; break
                                elif op in ("$eq", "=="):
                                    if not (val == target):
                                        match = False; break
                                elif op in ("$in", "in"):
                                    if val not in target:
                                        match = False; break
                                else:
                                    match = False; break
                            except TypeError:
                                match = False; break
                        if not match:
                            break
                    else:
                        if val != condition:
                            match = False
                            break
                if not match:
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

        return results

    def sample_uncertainty(self, sample_size: int = 10, k_clusters: int = 5) -> List[Dict[str, Any]]:
        """Identifies boundary items furthest from cluster centroids via K-Means."""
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
        placeholders = ",".join("?" for _ in vector_ids)
        cursor = self.conn.cursor()
        cursor.execute(
            f"SELECT vector_id, item_id, group_id, metadata_json FROM items WHERE vector_id IN ({placeholders})",
            vector_ids,
        )
        row_map = {row[0]: row for row in cursor.fetchall()}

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

    def close(self) -> None:
        """Safely closes the SQLite connection."""
        self.conn.close()



class CollectionManager:
    """Manages collection lifecycles, memory instances, and disk persistence."""

    def __init__(self, storage_dir: Path | str, dimension: int = 512):
        self.storage_dir = Path(storage_dir)
        self.collections_dir = self.storage_dir / "collections"
        self.collections_dir.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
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
    ) -> CollectionInstance:
        self._validate_collection_id(collection_id)

        target_dir = self.collections_dir / collection_id
        if collection_id in self._collections or target_dir.exists():
            raise ValueError(f"Collection '{collection_id}' already exists.")

        target_dir.mkdir(parents=True, exist_ok=False)

        config_data = {
            "collection_id": collection_id,
            "description": description or "",
            "metadata": metadata or {},
            "dimension": self.dimension,
        }
        config_file = target_dir / "config.json"
        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)

        instance = CollectionInstance(
            collection_id=collection_id,
            storage_path=target_dir,
            dimension=self.dimension,
        )
        self._collections[collection_id] = instance
        return instance

    def get_collection(self, collection_id: str) -> Optional[CollectionInstance]:
        return self._collections.get(collection_id)

    def delete_collection(self, collection_id: str) -> bool:
        """Safely closes connections, clears in-memory instance, and purges on-disk assets."""
        target_dir = self.collections_dir / collection_id
        if collection_id not in self._collections and not target_dir.exists():
            return False

        if collection_id in self._collections:
            instance = self._collections.pop(collection_id)
            instance.close()

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)

        return True


    def list_collections(self) -> List[Dict[str, Any]]:
        """Returns summaries of all active and discovered collections."""
        summaries = []
        for coll_id, instance in self._collections.items():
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

            summaries.append(
                {
                    "collection_id": coll_id,
                    "total_items": instance.total_items,
                    "description": desc,
                    "metadata": meta,
                    "persisted": instance.index_path.exists(),
                }
            )
        return summaries

    def rehydrate_all(self) -> int:
        """Discovers and re-loads persisted collections from disk."""
        rehydrated = 0
        if not self.collections_dir.exists():
            return 0

        for item in self.collections_dir.iterdir():
            if item.is_dir() and item.name not in self._collections:
                coll_id = item.name
                if not COLLECTION_ID_PATTERN.match(coll_id):
                    continue

                dimension = self.dimension
                config_file = item / "config.json"
                if config_file.exists():
                    try:
                        with open(config_file, "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                            dimension = cfg.get("dimension", self.dimension)
                    except Exception:
                        pass

                instance = CollectionInstance(
                    collection_id=coll_id,
                    storage_path=item,
                    dimension=dimension,
                )
                self._collections[coll_id] = instance
                rehydrated += 1

        return rehydrated


# Global singleton manager using default storage path
collection_manager = CollectionManager(
    storage_dir=os.environ.get("STORAGE_PATH", "./storage")
)

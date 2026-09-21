from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.engine import engine


class DomainAdapter(nn.Module):
    """
    A lightweight, collection-specific linear projection adapter head.
    Initialized to identity so it initially preserves the base representation space.
    """

    def __init__(self, dimension: int = 512):
        super().__init__()
        self.dimension = dimension
        self.fc = nn.Linear(dimension, dimension, bias=False)
        eye_np = np.eye(dimension, dtype=np.float32)
        eye_mat = torch.from_numpy(eye_np).clone()
        self.fc.weight = nn.Parameter(eye_mat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
            projected = self.fc(x)
            normalized = F.normalize(projected, p=2, dim=-1)
            return normalized.squeeze(0)
        projected = self.fc(x)
        return F.normalize(projected, p=2, dim=-1)

    def save(self, path: Path | str) -> None:
        torch.save(self.state_dict(), str(path))

    @classmethod
    def load(cls, path: Path | str, dimension: int = 512) -> "DomainAdapter":
        adapter = cls(dimension=dimension)
        adapter.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
        adapter.eval()
        return adapter


def train_collection_adapter(
    adapter: DomainAdapter,
    item_vectors: np.ndarray,
    target_vectors: np.ndarray,
    epochs: int = 10,
    lr: float = 0.01,
) -> DomainAdapter:
    if engine.model is not None:
        engine.model.eval()
        for p in engine.model.parameters():
            p.requires_grad = False

    adapter.train()
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, foreach=False)

    x_tensor = torch.from_numpy(np.ascontiguousarray(item_vectors, dtype=np.float32))
    y_tensor = torch.from_numpy(np.ascontiguousarray(target_vectors, dtype=np.float32))
    y_tensor = F.normalize(y_tensor, p=2, dim=-1)

    for _ in range(epochs):
        optimizer.zero_grad()
        projected = adapter(x_tensor)
        cos_sim = F.cosine_similarity(projected, y_tensor, dim=-1)
        loss = (1.0 - cos_sim).mean()
        loss.backward()
        optimizer.step()

    adapter.eval()
    return adapter


import threading

_collection_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def get_collection_lock(collection_id: str) -> threading.Lock:
    with _locks_guard:
        if collection_id not in _collection_locks:
            _collection_locks[collection_id] = threading.Lock()
        return _collection_locks[collection_id]


def run_collection_fine_tuning(
    collection_id: str,
    training_pairs: list,
    epochs: int = 10,
    lr: float = 0.01,
) -> None:
    from core.collection_manager import collection_manager

    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        return

    lock = get_collection_lock(collection_id)
    with lock:
        item_vectors = []
        target_vectors = []
        for pair in training_pairs:
            item_id = pair.get("item_id")
            text = pair.get("text")
            if not item_id or not text:
                continue
            item_vec = coll.get_item_vector(item_id)
            if item_vec is None:
                continue
            text_vec = engine.get_text_embedding(text)
            item_vectors.append(item_vec)
            target_vectors.append(text_vec)

        if not item_vectors:
            return

        adapter = coll.adapter
        if adapter is None:
            adapter = DomainAdapter(dimension=coll.dimension)

        trained_adapter = train_collection_adapter(
            adapter=adapter,
            item_vectors=np.array(item_vectors),
            target_vectors=np.array(target_vectors),
            epochs=epochs,
            lr=lr,
        )
        coll.save_adapter(trained_adapter)

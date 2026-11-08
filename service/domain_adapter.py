from copy import deepcopy
from pathlib import Path
import time
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.engine import engine
from core.observability import emit_event, observe_histogram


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

    def clone(self, device: Optional[str] = None) -> "DomainAdapter":
        """Returns an independent copy of this adapter without sharing mutable weights."""
        cloned = DomainAdapter(dimension=self.dimension)
        cloned.load_state_dict(deepcopy(self.state_dict()))
        target_device = device if device is not None else next(self.parameters()).device
        cloned.to(target_device)
        cloned.eval()
        return cloned

    @classmethod
    def load(
        cls,
        path: Path | str,
        dimension: int = 512,
        device: Optional[str] = None,
    ) -> "DomainAdapter":
        adapter = cls(dimension=dimension)
        adapter.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
        if device is not None:
            adapter.to(device)
        adapter.eval()
        return adapter


def train_collection_adapter(
    adapter: DomainAdapter,
    item_vectors: np.ndarray,
    target_vectors: np.ndarray,
    epochs: int = 10,
    lr: float = 0.01,
) -> DomainAdapter:
    if epochs <= 0:
        raise ValueError("epochs must be greater than 0.")
    if lr <= 0:
        raise ValueError("lr must be greater than 0.")
    if engine.model is not None:
        engine.model.eval()
        for p in engine.model.parameters():
            p.requires_grad = False

    adapter.train()
    device = next(adapter.parameters()).device
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, foreach=False)

    x_tensor = torch.from_numpy(np.ascontiguousarray(item_vectors, dtype=np.float32)).to(device)
    y_tensor = torch.from_numpy(np.ascontiguousarray(target_vectors, dtype=np.float32)).to(device)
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

    start = time.perf_counter()
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        elapsed = time.perf_counter() - start
        observe_histogram(
            "vision_transfer_training_duration_seconds",
            elapsed,
            labels={"collection_id": collection_id, "status": "error"},
        )
        emit_event(
            "adapter_training_failed",
            collection_id=collection_id,
            error_type="collection_not_found",
            duration_ms=elapsed * 1000,
        )
        return

    emit_event(
        "adapter_training_started",
        count_as_request=False,
        collection_id=collection_id,
        adapter_version=coll.adapter_version,
        training_pairs_count=len(training_pairs),
    )

    lock = get_collection_lock(collection_id)
    with lock:
        try:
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
                elapsed = time.perf_counter() - start
                observe_histogram(
                    "vision_transfer_training_duration_seconds",
                    elapsed,
                    labels={"collection_id": collection_id, "status": "error"},
                )
                emit_event(
                    "adapter_training_failed",
                    collection_id=collection_id,
                    adapter_version=coll.adapter_version,
                    error_type="no_valid_training_pairs",
                    duration_ms=elapsed * 1000,
                )
                return

            # Clone live adapter so concurrent searches never observe partially updated training weights.
            candidate_adapter = (
                coll.adapter.clone(device=engine.device)
                if coll.adapter is not None
                else DomainAdapter(dimension=coll.dimension).to(engine.device)
            )

            trained_adapter = train_collection_adapter(
                adapter=candidate_adapter,
                item_vectors=np.array(item_vectors),
                target_vectors=np.array(target_vectors),
                epochs=epochs,
                lr=lr,
            )
            coll.save_adapter(trained_adapter)
            elapsed = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_training_duration_seconds",
                elapsed,
                labels={"collection_id": collection_id, "status": "success"},
            )
            emit_event(
                "adapter_training_completed",
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                result_count=len(item_vectors),
                duration_ms=elapsed * 1000,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_training_duration_seconds",
                elapsed,
                labels={"collection_id": collection_id, "status": "error"},
            )
            emit_event(
                "adapter_training_failed",
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type=type(exc).__name__,
                error=str(exc),
                duration_ms=elapsed * 1000,
            )
            raise

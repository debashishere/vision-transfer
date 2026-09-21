import numpy as np
import pytest
import torch
from pathlib import Path

from core.collection_manager import CollectionManager, CollectionInstance
from core.engine import engine


def test_domain_adapter_leaves_base_clip_weights_frozen(tmp_path: Path):
    from service.domain_adapter import DomainAdapter, train_collection_adapter

    adapter = DomainAdapter(dimension=512)
    # Adapter parameters should require grad
    assert all(p.requires_grad for p in adapter.parameters())

    if engine.model is None:
        engine.model = torch.nn.Linear(10, 10)

    # Train adapter
    train_collection_adapter(
        adapter=adapter,
        item_vectors=np.zeros((1, 512), dtype=np.float32),
        target_vectors=np.zeros((1, 512), dtype=np.float32),
        epochs=1,
    )

    # Base model parameters must remain strictly frozen
    for p in engine.model.parameters():
        assert not p.requires_grad


def test_domain_adapter_training_updates_projection(tmp_path: Path):
    from service.domain_adapter import DomainAdapter, train_collection_adapter

    adapter = DomainAdapter(dimension=512)
    initial_weights = adapter.fc.weight.clone().detach()

    # Synthetic item vector and target text vector (orthogonal initially)
    item_vec = np.zeros(512, dtype=np.float32)
    item_vec[0] = 1.0

    target_vec = np.zeros(512, dtype=np.float32)
    target_vec[1] = 1.0

    # Initial similarity should be 0.0 (orthogonal)
    with torch.no_grad():
        init_proj = adapter(torch.tensor(item_vec).unsqueeze(0)).squeeze(0).numpy()
    init_sim = float(np.dot(init_proj, target_vec))
    assert abs(init_sim) < 1e-3

    # Train adapter on this pair
    trained_adapter = train_collection_adapter(
        adapter=adapter,
        item_vectors=np.array([item_vec]),
        target_vectors=np.array([target_vec]),
        epochs=15,
        lr=0.05,
    )

    # Weights must be updated
    assert not torch.equal(initial_weights, trained_adapter.fc.weight)

    # Adapted item vector should now have significantly higher similarity with target
    with torch.no_grad():
        adapted_proj = trained_adapter(torch.tensor(item_vec).unsqueeze(0)).squeeze(0).numpy()
    adapted_sim = float(np.dot(adapted_proj, target_vec))
    assert adapted_sim > 0.5


def test_collection_adapter_persistence_and_rehydration(tmp_path: Path):
    from service.domain_adapter import DomainAdapter

    coll_dir = tmp_path / "collections" / "test_adapted_coll"
    coll_dir.mkdir(parents=True, exist_ok=True)
    coll = CollectionInstance(collection_id="test_adapted_coll", storage_path=coll_dir, dimension=512)

    assert not coll.has_adapter
    assert coll.adapter_path == coll_dir / "adapter.pt"

    # Create and save an adapter
    adapter = DomainAdapter(dimension=512)
    # Modify weights to be distinct
    with torch.no_grad():
        adapter.fc.weight.fill_(0.5)
    coll.save_adapter(adapter)

    assert coll.has_adapter
    assert coll.adapter_path.exists()

    # Re-instantiate collection from same path and check rehydration
    reloaded_coll = CollectionInstance(collection_id="test_adapted_coll", storage_path=coll_dir, dimension=512)
    assert reloaded_coll.has_adapter
    assert torch.equal(reloaded_coll.adapter.fc.weight, adapter.fc.weight)

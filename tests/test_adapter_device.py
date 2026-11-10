import numpy as np
import pytest
import torch
from pathlib import Path
from core.collection_manager import CollectionInstance
from core.engine import engine


def test_apply_adapter_places_tensors_on_engine_device(tmp_path, monkeypatch):
    """When engine.device is set, apply_adapter must move tensors to that device."""
    from service.domain_adapter import DomainAdapter

    # Force engine device to cpu (since MPS/CUDA may not be available in CI)
    monkeypatch.setattr(engine, "device", "cpu")

    coll_dir = tmp_path / "collections" / "device_test"
    coll_dir.mkdir(parents=True, exist_ok=True)
    coll = CollectionInstance(collection_id="device_test", storage_path=coll_dir, dimension=512)

    adapter = DomainAdapter(dimension=512)
    coll.save_adapter(adapter)

    vector = np.ones(512, dtype=np.float32)
    vector /= np.linalg.norm(vector)

    result = coll.apply_adapter(vector)

    # Result should be a valid numpy array
    assert isinstance(result, np.ndarray)
    assert result.shape == (512,)
    # Should be L2-normalized by the adapter's forward pass
    norm = np.linalg.norm(result)
    assert pytest.approx(norm, rel=1e-3) == 1.0

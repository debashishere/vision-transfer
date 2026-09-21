import pytest
from pathlib import Path
from starlette.testclient import TestClient
import numpy as np

from main import app
from core.collection_manager import collection_manager
from core.engine import engine


def test_service_restart_auto_rehydrates_collections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Avoid re-loading CLIP weights on test lifespan
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    
    storage_dir = tmp_path / "storage"
    collections_dir = storage_dir / "collections"
    collections_dir.mkdir(parents=True, exist_ok=True)

    # 1. First app boot
    monkeypatch.setattr(collection_manager, "storage_dir", storage_dir)
    monkeypatch.setattr(collection_manager, "collections_dir", collections_dir)
    monkeypatch.setattr(collection_manager, "_collections", {})

    with TestClient(app) as client1:
        res = client1.post(
            "/collections",
            json={
                "collection_id": "persisted_store",
                "description": "Store that survives restarts",
                "metadata": {"env": "prod"},
            },
        )
        assert res.status_code == 201

        # Directly add some items via collection instance to simulate indexed data
        coll = collection_manager.get_collection("persisted_store")
        assert coll is not None
        vectors = np.array([[0.1] * 512, [0.2] * 512], dtype="float32")
        coll.add_items(
            vectors=vectors,
            item_ids=["sku_1", "sku_2"],
            group_ids=["grp_1", "grp_1"],
            metadatas=[{"color": "blue"}, {"color": "red"}],
        )
        assert coll.total_items == 2

    # 2. Simulate complete restart: clear in-memory collections map
    monkeypatch.setattr(collection_manager, "_collections", {})
    assert collection_manager.get_collection("persisted_store") is None

    # 3. Second app boot
    with TestClient(app) as client2:
        # On boot, lifespan calls collection_manager.rehydrate_all()
        res = client2.get("/collections")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "success"
        
        coll_entry = next(
            (c for c in data["collections"] if c["collection_id"] == "persisted_store"),
            None,
        )
        assert coll_entry is not None
        assert coll_entry["total_items"] == 2
        assert coll_entry["description"] == "Store that survives restarts"
        assert coll_entry["persisted"] is True

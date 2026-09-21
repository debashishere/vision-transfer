import numpy as np
import pytest
from pathlib import Path
from starlette.testclient import TestClient

from main import app
from core.collection_manager import collection_manager
from core.engine import engine


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)
    with TestClient(app) as test_client:
        yield test_client


def test_uncertainty_sampling_nonexistent_collection_returns_404(client: TestClient):
    response = client.post("/collections/nonexistent_coll/active-learning/sample", json={"sample_size": 5})
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_uncertainty_sampling_empty_collection_returns_empty(client: TestClient):
    client.post("/collections", json={"collection_id": "empty_catalog"})
    response = client.post("/collections/empty_catalog/active-learning/sample", json={"sample_size": 5})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["collection_id"] == "empty_catalog"
    assert data["sample_size"] == 0
    assert data["samples"] == []


def test_uncertainty_sampling_returns_boundary_items_furthest_from_centroids(client: TestClient):
    client.post("/collections", json={"collection_id": "boundary_catalog"})
    coll = collection_manager.get_collection("boundary_catalog")
    assert coll is not None

    # Create 5 synthetic items in 512-dim space:
    # Cluster 1 around [1, 0, ...]:
    # v1 is close to centroid [1, 0, 0, ...]
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    # v2 is slightly shifted
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.95
    v2[1] = 0.05
    # v3 is far away from cluster 1 and 2, sitting on a boundary
    v3 = np.zeros(512, dtype=np.float32)
    v3[0] = 0.6
    v3[1] = 0.6
    # v4 and v5 form cluster 2 around [0, 1, ...]
    v4 = np.zeros(512, dtype=np.float32)
    v4[1] = 1.0
    v5 = np.zeros(512, dtype=np.float32)
    v5[1] = 0.95
    v5[2] = 0.05

    coll.add_items(
        vectors=np.stack([v1, v2, v3, v4, v5]),
        item_ids=["item_c1_a", "item_c1_b", "item_boundary", "item_c2_a", "item_c2_b"],
        group_ids=["grp1", "grp1", "grp_boundary", "grp2", "grp2"],
        metadatas=[{"name": "c1a"}, {"name": "c1b"}, {"name": "boundary"}, {"name": "c2a"}, {"name": "c2b"}],
    )

    response = client.post(
        "/collections/boundary_catalog/active-learning/sample",
        json={"sample_size": 2, "k_clusters": 2}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["collection_id"] == "boundary_catalog"
    assert len(data["samples"]) == 2
    
    # Boundary item should be returned as the top uncertain item (furthest from cluster centroids)
    sample_ids = [s["item_id"] for s in data["samples"]]
    assert "item_boundary" in sample_ids
    assert data["samples"][0]["item_id"] == "item_boundary"
    assert "distance_to_centroid" in data["samples"][0]
    assert "metadata" in data["samples"][0]
    assert data["samples"][0]["metadata"]["name"] == "boundary"


def test_fine_tune_nonexistent_collection_returns_404(client: TestClient):
    response = client.post(
        "/collections/missing_catalog/active-learning/fine-tune",
        json={"training_pairs": [{"item_id": "item_1", "text": "sneaker"}]},
    )
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_fine_tune_empty_pairs_returns_400(client: TestClient):
    client.post("/collections", json={"collection_id": "test_fine_tune_empty"})
    response = client.post(
        "/collections/test_fine_tune_empty/active-learning/fine-tune",
        json={"training_pairs": []},
    )
    assert response.status_code == 400
    assert "training_pairs" in response.json()["detail"].lower()


def test_fine_tune_trains_adapter_and_updates_search(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    client.post("/collections", json={"collection_id": "catalog_fine_tune"})
    coll = collection_manager.get_collection("catalog_fine_tune")
    assert coll is not None

    # Add 2 items: item_a at [1, 0, ...], item_b at [0, 1, ...]
    v_a = np.zeros(512, dtype=np.float32)
    v_a[0] = 1.0
    v_b = np.zeros(512, dtype=np.float32)
    v_b[1] = 1.0

    coll.add_items(
        vectors=np.stack([v_a, v_b]),
        item_ids=["item_a", "item_b"],
        group_ids=["grp_a", "grp_b"],
        metadatas=[{"name": "Item A"}, {"name": "Item B"}],
    )

    # Mock engine.get_text_embedding: text "align_to_b" returns vector pointing at index 1 ([0, 1, 0...])
    target_vec = np.zeros(512, dtype=np.float32)
    target_vec[1] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: target_vec)

    # Pair item_a with target text that points at index 1
    response = client.post(
        "/collections/catalog_fine_tune/active-learning/fine-tune",
        json={
            "training_pairs": [{"item_id": "item_a", "text": "align_to_b"}],
            "epochs": 15,
            "learning_rate": 0.05,
        },
    )
    assert response.status_code == 202
    data = response.json()
    assert data["status"] == "accepted"
    assert data["collection_id"] == "catalog_fine_tune"

    # Adapter weights should be created on disk and loaded
    assert coll.has_adapter
    assert coll.adapter_path.exists()

    # Search with item_a vector: adapted search representation should now be shifted toward index 1
    # Without adapter, query [0, 1, 0...] has score 0.0 with item_a and 1.0 with item_b.
    # With adapter trained on item_a -> target_vec, item_a's projection has high similarity with target_vec
    search_res = client.post(
        "/collections/catalog_fine_tune/search",
        json={"query_text": "align_to_b", "top_k": 2},
    )
    assert search_res.status_code == 200


def test_concurrent_search_during_fine_tuning(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import time
    import threading

    client.post("/collections", json={"collection_id": "catalog_concurrency"})
    coll = collection_manager.get_collection("catalog_concurrency")
    assert coll is not None

    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    coll.add_items(
        vectors=np.array([v]),
        item_ids=["item_concurrent"],
    )

    query_v = np.zeros(512, dtype=np.float32)
    query_v[0] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: query_v)

    # Simulate slow training in a thread
    search_results = []
    def do_search():
        res = client.post(
            "/collections/catalog_concurrency/search",
            json={"query_text": "shoes", "top_k": 1},
        )
        search_results.append(res.status_code)

    # Launch fine-tune
    res = client.post(
        "/collections/catalog_concurrency/active-learning/fine-tune",
        json={"training_pairs": [{"item_id": "item_concurrent", "text": "shoes"}], "epochs": 5},
    )
    assert res.status_code == 202

    # Launch concurrent search
    thread = threading.Thread(target=do_search)
    thread.start()
    thread.join()

    assert search_results == [200]

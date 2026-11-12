import pytest
from pathlib import Path
from starlette.testclient import TestClient

from main import app
from core.collection_manager import collection_manager
from core.engine import engine


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Configure collection_manager to use an isolated temp directory for tests
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)
    with TestClient(app) as test_client:
        yield test_client


def test_create_and_list_collections_api(client: TestClient):
    # 1. Create collection
    payload = {
        "collection_id": "apparel_v1",
        "description": "Footwear and accessories",
        "metadata": {"tenant_id": "merchant_99"},
    }
    res = client.post("/collections", json=payload)
    assert res.status_code == 201
    data = res.json()
    assert data["status"] == "success"
    assert data["collection_id"] == "apparel_v1"

    # 2. List collections
    res_list = client.get("/collections")
    assert res_list.status_code == 200
    list_data = res_list.json()
    assert list_data["status"] == "success"
    assert len(list_data["collections"]) == 1
    assert list_data["collections"][0]["collection_id"] == "apparel_v1"
    assert list_data["collections"][0]["total_items"] == 0
    assert list_data["collections"][0]["description"] == "Footwear and accessories"


def test_create_duplicate_collection_returns_error(client: TestClient):
    payload = {"collection_id": "duplicate_test"}
    res1 = client.post("/collections", json=payload)
    assert res1.status_code == 201

    res2 = client.post("/collections", json=payload)
    assert res2.status_code == 400
    assert "already exists" in res2.json()["detail"].lower()


def test_delete_collection_api(client: TestClient):
    payload = {"collection_id": "coll_to_delete"}
    client.post("/collections", json=payload)

    del_res = client.delete("/collections/coll_to_delete")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "success"

    # Verify not in list
    res_list = client.get("/collections")
    assert len(res_list.json()["collections"]) == 0

    # Delete again returns 404
    del_again = client.delete("/collections/coll_to_delete")
    assert del_again.status_code == 404

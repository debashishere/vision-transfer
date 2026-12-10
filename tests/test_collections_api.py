from collections import OrderedDict
import numpy as np
import pytest
from pathlib import Path
from starlette.testclient import TestClient

from main import app
from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import EmbeddingProvider, model_registry, register_embedding_provider


class _DummyEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_id: str, dimension: int = 384, supports_text: bool = True):
        self.model_id = model_id
        self.dimension = dimension
        self.supports_text = supports_text
        self.trust_remote_code = False
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def embed_image(self, image) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = 1.0
        return vec

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = 1.0
        return vec


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Configure collection_manager to use an isolated temp directory for tests
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    monkeypatch.setattr(model_registry, "_providers", dict(model_registry._providers))
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict(model_registry._loaded_lru))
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


def test_create_collection_binds_default_and_custom_embedding_model_and_rejects_unknown(
    client: TestClient,
):
    register_embedding_provider(_DummyEmbeddingProvider("vendor/embed-384", dimension=384))

    default_res = client.post("/collections", json={"collection_id": "default_bound"})
    assert default_res.status_code == 201
    default_data = default_res.json()
    assert default_data["embedding_model_id"] == "openai/clip-vit-base-patch32"
    assert default_data["dimension"] == 512

    custom_res = client.post(
        "/collections",
        json={"collection_id": "custom_bound", "embedding_model_id": "vendor/embed-384"},
    )
    assert custom_res.status_code == 201
    custom_data = custom_res.json()
    assert custom_data["embedding_model_id"] == "vendor/embed-384"
    assert custom_data["dimension"] == 384

    bad_res = client.post(
        "/collections",
        json={"collection_id": "bad_bound", "embedding_model_id": "vendor/does-not-exist"},
    )
    assert bad_res.status_code == 400
    assert "unknown" in bad_res.json()["detail"].lower()

    list_res = client.get("/collections")
    assert list_res.status_code == 200
    by_id = {c["collection_id"]: c for c in list_res.json()["collections"]}
    assert by_id["default_bound"]["embedding_model_id"] == "openai/clip-vit-base-patch32"
    assert by_id["default_bound"]["dimension"] == 512
    assert by_id["custom_bound"]["embedding_model_id"] == "vendor/embed-384"
    assert by_id["custom_bound"]["dimension"] == 384


def test_patch_collection_rejects_embedding_model_change_when_populated_with_409(
    client: TestClient,
):
    register_embedding_provider(_DummyEmbeddingProvider("vendor/embed-384", dimension=384))
    register_embedding_provider(_DummyEmbeddingProvider("vendor/embed-768", dimension=768))

    assert (
        client.post(
            "/collections",
            json={"collection_id": "mutable_while_empty", "embedding_model_id": "vendor/embed-384"},
        ).status_code
        == 201
    )

    # Empty collection can switch embedding_model_id cleanly (and unknown model returns 400)
    bad_patch = client.patch(
        "/collections/mutable_while_empty",
        json={"embedding_model_id": "vendor/missing"},
    )
    assert bad_patch.status_code == 400

    empty_patch = client.patch(
        "/collections/mutable_while_empty",
        json={"embedding_model_id": "vendor/embed-768", "description": "Updated"},
    )
    assert empty_patch.status_code == 200
    assert empty_patch.json()["embedding_model_id"] == "vendor/embed-768"
    assert empty_patch.json()["dimension"] == 768

    # Index an item -> embedding_model_id is now immutable
    coll = collection_manager.get_collection("mutable_while_empty")
    assert coll is not None
    vec = np.zeros((1, 768), dtype=np.float32)
    vec[0, 0] = 1.0
    coll.add_items(vectors=vec, item_ids=["item_1"])

    conflict_res = client.patch(
        "/collections/mutable_while_empty",
        json={"embedding_model_id": "vendor/embed-384"},
    )
    assert conflict_res.status_code == 409
    assert "immutable" in conflict_res.json()["detail"].lower() or "indexed" in conflict_res.json()["detail"].lower()

    # Passing the same embedding_model_id or updating description/metadata remains allowed
    same_model_res = client.patch(
        "/collections/mutable_while_empty",
        json={"embedding_model_id": "vendor/embed-768", "description": "Still 768"},
    )
    assert same_model_res.status_code == 200
    assert same_model_res.json()["embedding_model_id"] == "vendor/embed-768"

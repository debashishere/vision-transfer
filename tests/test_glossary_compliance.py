"""Tests that the codebase conforms to the CONTEXT.md glossary and has no legacy endpoints."""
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


def test_engine_exports_inference_engine_not_arsenal():
    """CONTEXT.md forbids 'Visual Art Arsenal'. Engine class must be InferenceEngine."""
    from core import engine as engine_module
    assert hasattr(engine_module, "InferenceEngine"), "Engine module must export InferenceEngine"
    assert not hasattr(engine_module, "ArsenalEngine"), "ArsenalEngine is forbidden by glossary"


def test_engine_has_no_artist_mapping():
    """CONTEXT.md forbids 'artist'. Engine must not have artist_mapping."""
    from core.engine import engine as eng
    assert not hasattr(eng, "artist_mapping"), "artist_mapping is forbidden by glossary"


def test_health_returns_domain_correct_fields(client: TestClient):
    """Health endpoint must use 'items_indexed' not 'artworks_indexed'."""
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert "artworks_indexed" not in data, "artworks_indexed is forbidden by glossary"
    assert "collections_count" in data, "Health should report collections_count"


def test_no_legacy_gallery_routes_exist(client: TestClient):
    """Legacy /gallery/add, /recommend, /train/transflow routes must not exist."""
    # These should all return 404 (route not found), not 405 (method not allowed)
    res_gallery = client.post("/gallery/add", data={"artist_id": "test"})
    assert res_gallery.status_code == 404, "/gallery/add should not exist"

    res_recommend = client.post("/recommend")
    assert res_recommend.status_code == 404, "/recommend should not exist"

    res_train = client.post("/train/transflow")
    assert res_train.status_code == 404, "/train/transflow should not exist"


def test_no_legacy_gallery_tag_in_openapi(client: TestClient):
    """OpenAPI spec must not contain Legacy Gallery tag."""
    res = client.get("/openapi.json")
    assert res.status_code == 200
    spec = res.json()
    tag_names = [t["name"] for t in spec.get("tags", [])]
    assert "Legacy Gallery" not in tag_names

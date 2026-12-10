from pathlib import Path
from collections import OrderedDict

import numpy as np
import pytest
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import EmbeddingProvider, model_registry, register_embedding_provider
from main import app


class DummyPluginProvider(EmbeddingProvider):
    def __init__(self, model_id: str, dimension: int = 384, supports_text: bool = False):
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


@pytest.fixture
def isolated_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "model", None)
    monkeypatch.setattr(engine, "processor", None)
    monkeypatch.setattr(engine, "ready", False)
    monkeypatch.setattr(engine, "device", "cpu")

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(model_registry, "_providers", dict(model_registry._providers))
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict(model_registry._loaded_lru))

    with TestClient(app) as client:
        yield client


def test_get_models_lists_default_clip_and_plugin_with_live_load_status(
    isolated_api_client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    res = isolated_api_client.get("/models")
    assert res.status_code == 200
    payload = res.json()
    assert payload["status"] == "success"
    assert payload["default_embedding_model"] == "openai/clip-vit-base-patch32"

    by_id = {m["model_id"]: m for m in payload["models"]}
    assert by_id["openai/clip-vit-base-patch32"] == {
        "model_id": "openai/clip-vit-base-patch32",
        "kind": "embedding",
        "dimension": 512,
        "supports_text": True,
        "loaded": False,
        "is_default": True,
        "trust_remote_code": False,
    }

    # Register an additional image-only plugin and load the default CLIP model
    register_embedding_provider(
        DummyPluginProvider("facebook/dinov2-small", dimension=384, supports_text=False)
    )
    monkeypatch.setattr(engine, "model", object())
    monkeypatch.setattr(engine, "processor", object())
    monkeypatch.setattr(engine, "ready", True)
    model_registry.get_embedding_provider("facebook/dinov2-small")

    res_after = isolated_api_client.get("/models")
    assert res_after.status_code == 200
    after_by_id = {m["model_id"]: m for m in res_after.json()["models"]}

    assert after_by_id["openai/clip-vit-base-patch32"]["loaded"] is True
    assert after_by_id["facebook/dinov2-small"] == {
        "model_id": "facebook/dinov2-small",
        "kind": "embedding",
        "dimension": 384,
        "supports_text": False,
        "loaded": True,
        "is_default": False,
        "trust_remote_code": False,
    }

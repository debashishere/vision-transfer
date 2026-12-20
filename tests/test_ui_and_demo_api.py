from collections import OrderedDict
import io
from pathlib import Path
import time
import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import EmbeddingProvider, model_registry
from main import app


class _DeterministicProvider(EmbeddingProvider):
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", dimension: int = 512):
        self.model_id = model_id
        self.dimension = dimension
        self.supports_text = True
        self.trust_remote_code = False
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def embed_image(self, image) -> np.ndarray:
        arr = np.asarray(image.resize((8, 8)), dtype=np.float32).mean(axis=(0, 1))
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[:3] = arr / (np.linalg.norm(arr) + 1e-8)
        return vec

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lower = text.lower()
        if "red" in lower:
            vec[0] = 1.0
        elif "green" in lower:
            vec[1] = 1.0
        elif "blue" in lower:
            vec[2] = 1.0
        else:
            vec[0] = 0.577
            vec[1] = 0.577
            vec[2] = 0.577
        return vec


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    provider = _DeterministicProvider()
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    monkeypatch.setattr(model_registry, "_providers", {"openai/clip-vit-base-patch32": provider})
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict())
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)
    with TestClient(app) as test_client:
        yield test_client


def test_ui_root_and_static_assets_served(client: TestClient):
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "Vision Transfer" in root_res.text

    js_res = client.get("/ui/app.js")
    assert js_res.status_code == 200
    assert "executeSearch" in js_res.text

    css_res = client.get("/ui/styles.css")
    assert css_res.status_code == 200


def test_collection_detail_items_and_thumbnail_upload(client: TestClient):
    assert client.post("/collections", json={"collection_id": "ui_catalog"}).status_code == 201

    detail_res = client.get("/collections/ui_catalog")
    assert detail_res.status_code == 200
    coll = detail_res.json()["collection"]
    assert coll["collection_id"] == "ui_catalog"
    assert coll["supports_text"] is True
    assert coll["has_adapter"] is False

    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(220, 30, 30)).save(img_buf, format="PNG")
    upload_res = client.post(
        "/collections/ui_catalog/items/upload",
        files={"files": ("shoe.png", img_buf.getvalue(), "image/png")},
        data={"item_ids": '["sku_red_001"]', "group_id": "grp_shoes", "metadata": '{"color":"red"}'},
    )
    assert upload_res.status_code == 200
    assert upload_res.json()["ingested_count"] == 1

    items_res = client.get("/collections/ui_catalog/items?q=red")
    assert items_res.status_code == 200
    page = items_res.json()
    assert page["total"] == 1
    assert page["items"][0]["item_id"] == "sku_red_001"
    assert page["items"][0]["has_thumbnail"] is True

    thumb_res = client.get("/collections/ui_catalog/items/sku_red_001/image")
    assert thumb_res.status_code == 200
    assert thumb_res.headers["content-type"].startswith("image/")


def test_demo_assets_and_seed_and_search_use_adapter_toggle(client: TestClient):
    assets_res = client.get("/demo/assets")
    assert assets_res.status_code == 200
    assets = assets_res.json()
    assert len(assets["query_images"]) > 0
    assert len(assets["suggested_queries"]) > 0

    first_asset = assets["query_images"][0]["filename"]
    asset_file_res = client.get(f"/demo/assets/{first_asset}")
    assert asset_file_res.status_code == 200

    seed_res = client.post(
        "/demo/seed",
        json={"collection_id": "demo_smoke", "dataset": "smoke", "reset": True},
    )
    assert seed_res.status_code == 200
    seed_data = seed_res.json()
    assert seed_data["ingested_count"] == 3
    assert seed_data["total_items"] == 3

    # Fine-tune adapter and verify status endpoint + use_adapter toggle
    ft_res = client.post(
        "/collections/demo_smoke/active-learning/fine-tune",
        json={
            "training_pairs": [{"item_id": "blue_fixture_001", "text": "a solid blue square"}],
            "epochs": 5,
            "learning_rate": 0.01,
        },
    )
    assert ft_res.status_code == 202

    status_data = None
    for _ in range(30):
        st = client.get("/collections/demo_smoke/active-learning/status")
        assert st.status_code == 200
        status_data = st.json()
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert status_data is not None
    assert status_data["status"] == "completed"
    assert status_data["has_adapter"] is True
    assert status_data["initial_loss"] is not None
    assert status_data["final_loss"] is not None

    base_search = client.post(
        "/collections/demo_smoke/search",
        json={"query_text": "blue", "top_k": 2, "use_adapter": False},
    )
    assert base_search.status_code == 200
    assert base_search.json()["adapter_used"] is False

    adapted_search = client.post(
        "/collections/demo_smoke/search",
        json={"query_text": "blue", "top_k": 2, "use_adapter": True},
    )
    assert adapted_search.status_code == 200
    assert adapted_search.json()["adapter_used"] is True


def test_observability_summary_and_evaluation_endpoints(client: TestClient):
    client.get("/collections")
    obs_res = client.get("/observability/summary?limit=10")
    assert obs_res.status_code == 200
    obs = obs_res.json()
    assert obs["status"] == "success"
    assert isinstance(obs["events"], list)
    assert isinstance(obs["counters"], list)

    eval_status = client.get("/evaluation/status")
    assert eval_status.status_code == 200
    assert "status" in eval_status.json()

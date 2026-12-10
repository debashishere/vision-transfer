from collections import OrderedDict
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import EmbeddingProvider, model_registry, register_embedding_provider
from main import app


class _DeterministicProvider(EmbeddingProvider):
    """Deterministic fake provider encoding dominant color/keyword into fixed-dim unit vectors."""

    def __init__(self, model_id: str, dimension: int, supports_text: bool = True):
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
        arr = np.asarray(image, dtype=np.float32)
        mean_rgb = arr.mean(axis=(0, 1))
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = float(mean_rgb[0])
        vec[1] = float(mean_rgb[1])
        vec[2] = float(mean_rgb[2])
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = text.lower()
        if "red" in lowered:
            vec[0] = 1.0
        elif "green" in lowered:
            vec[1] = 1.0
        elif "blue" in lowered:
            vec[2] = 1.0
        else:
            vec[3] = 1.0
        return vec


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "model", None)
    monkeypatch.setattr(engine, "processor", None)
    monkeypatch.setattr(engine, "ready", False)
    monkeypatch.setattr(engine, "device", "cpu")

    storage_dir = tmp_path / "storage"
    collections_dir = storage_dir / "collections"
    collections_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(collection_manager, "storage_dir", storage_dir)
    monkeypatch.setattr(collection_manager, "collections_dir", collections_dir)
    monkeypatch.setattr(collection_manager, "_collections", {})

    monkeypatch.setattr(model_registry, "_providers", dict(model_registry._providers))
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict(model_registry._loaded_lru))
    return tmp_path


def test_ingestion_and_search_resolve_bound_384d_provider(isolated_env: Path):
    register_embedding_provider(_DeterministicProvider("vendor/siglip-384", dimension=384))

    red_img = isolated_env / "red.png"
    blue_img = isolated_env / "blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    with TestClient(app) as client:
        create_res = client.post(
            "/collections",
            json={"collection_id": "catalog_384", "embedding_model_id": "vendor/siglip-384"},
        )
        assert create_res.status_code == 201
        assert create_res.json()["dimension"] == 384

        ingest_res = client.post(
            "/collections/catalog_384/items",
            json={
                "items": [
                    {"item_id": "item_red", "image_path": str(red_img), "metadata": {"color": "red"}},
                    {"item_id": "item_blue", "image_path": str(blue_img), "metadata": {"color": "blue"}},
                ]
            },
        )
        assert ingest_res.status_code == 200
        assert ingest_res.json()["ingested_count"] == 2

        text_search = client.post(
            "/collections/catalog_384/search",
            json={"query_text": "blue jacket", "top_k": 1},
        )
        assert text_search.status_code == 200
        assert text_search.json()["results"][0]["item_id"] == "item_blue"

        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color=(255, 0, 0)).save(buf, format="PNG")
        img_search = client.post(
            "/collections/catalog_384/search",
            files={"file": ("query.png", buf.getvalue(), "image/png")},
            data={"top_k": "1"},
        )
        assert img_search.status_code == 200
        assert img_search.json()["results"][0]["item_id"] == "item_red"


def test_multi_dimension_collections_end_to_end_ingestion_search_adapter_training_and_restart(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    provider_384 = _DeterministicProvider("vendor/siglip-384", dimension=384)
    provider_512 = _DeterministicProvider("openai/clip-vit-base-patch32", dimension=512)
    register_embedding_provider(provider_384)

    # Wire default CLIP engine methods to deterministic 512-d behavior without loading HF weights
    monkeypatch.setattr(engine, "get_embedding", provider_512.embed_image)
    monkeypatch.setattr(engine, "get_text_embedding", provider_512.embed_text)

    red_img = isolated_env / "red.png"
    green_img = isolated_env / "green.png"
    blue_img = isolated_env / "blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 255, 0)).save(green_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    # --- Boot 1: create 384-d and 512-d collections, ingest, search, fine-tune adapters ---
    with TestClient(app) as client1:
        assert (
            client1.post(
                "/collections",
                json={"collection_id": "coll_384", "embedding_model_id": "vendor/siglip-384"},
            ).status_code
            == 201
        )
        assert (
            client1.post(
                "/collections",
                json={"collection_id": "coll_512"},
            ).status_code
            == 201
        )

        for cid in ("coll_384", "coll_512"):
            ingest_res = client1.post(
                f"/collections/{cid}/items",
                json={
                    "items": [
                        {"item_id": "sku_red", "image_path": str(red_img)},
                        {"item_id": "sku_green", "image_path": str(green_img)},
                        {"item_id": "sku_blue", "image_path": str(blue_img)},
                    ]
                },
            )
            assert ingest_res.status_code == 200
            assert ingest_res.json()["ingested_count"] == 3

        # Baseline search before fine-tuning: red image matches sku_red
        red_buf = io.BytesIO()
        Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_buf, format="PNG")
        pre_384 = client1.post(
            "/collections/coll_384/search",
            files={"file": ("red.png", red_buf.getvalue(), "image/png")},
            data={"top_k": "1"},
        )
        assert pre_384.status_code == 200
        assert pre_384.json()["results"][0]["item_id"] == "sku_red"

        # Fine-tune 384-d collection so sku_red projects toward "blue"
        ft_384 = client1.post(
            "/collections/coll_384/active-learning/fine-tune",
            json={
                "training_pairs": [{"item_id": "sku_red", "text": "blue"}],
                "epochs": 30,
                "learning_rate": 0.1,
            },
        )
        assert ft_384.status_code == 202

        # Fine-tune 512-d collection so sku_green projects toward "blue"
        ft_512 = client1.post(
            "/collections/coll_512/active-learning/fine-tune",
            json={
                "training_pairs": [{"item_id": "sku_green", "text": "blue"}],
                "epochs": 30,
                "learning_rate": 0.1,
            },
        )
        assert ft_512.status_code == 202

        c384 = collection_manager.get_collection("coll_384")
        c512 = collection_manager.get_collection("coll_512")
        assert c384 is not None and c384.has_adapter and c384.adapter.dimension == 384
        assert c512 is not None and c512.has_adapter and c512.adapter.dimension == 512

    # --- Simulate service restart ---
    for c in list(collection_manager._collections.values()):
        c.close()
    monkeypatch.setattr(collection_manager, "_collections", {})

    # --- Boot 2: auto-rehydrate and verify multi-dimension search + adapters ---
    with TestClient(app) as client2:
        list_res = client2.get("/collections")
        assert list_res.status_code == 200
        by_id = {c["collection_id"]: c for c in list_res.json()["collections"]}

        assert by_id["coll_384"]["embedding_model_id"] == "vendor/siglip-384"
        assert by_id["coll_384"]["dimension"] == 384
        assert by_id["coll_384"]["total_items"] == 3

        assert by_id["coll_512"]["embedding_model_id"] == "openai/clip-vit-base-patch32"
        assert by_id["coll_512"]["dimension"] == 512
        assert by_id["coll_512"]["total_items"] == 3

        c384_re = collection_manager.get_collection("coll_384")
        c512_re = collection_manager.get_collection("coll_512")
        assert c384_re is not None and c384_re.has_adapter and c384_re.adapter.dimension == 384
        assert c512_re is not None and c512_re.has_adapter and c512_re.adapter.dimension == 512

        post_384 = client2.post(
            "/collections/coll_384/search",
            files={"file": ("red.png", red_buf.getvalue(), "image/png")},
            data={"top_k": "3"},
        )
        assert post_384.status_code == 200
        assert post_384.json()["results"][0]["item_id"] == "sku_blue"

        green_buf = io.BytesIO()
        Image.new("RGB", (16, 16), color=(0, 255, 0)).save(green_buf, format="PNG")
        post_512 = client2.post(
            "/collections/coll_512/search",
            files={"file": ("green.png", green_buf.getvalue(), "image/png")},
            data={"top_k": "3"},
        )
        assert post_512.status_code == 200
        assert post_512.json()["results"][0]["item_id"] == "sku_blue"

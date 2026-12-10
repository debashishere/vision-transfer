from collections import OrderedDict
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import (
    EmbeddingProvider,
    UnsupportedModalityError,
    model_registry,
    register_embedding_provider,
)
from main import app


class _ImageOnlyTestProvider(EmbeddingProvider):
    def __init__(self, model_id: str = "facebook/dinov2-small", dimension: int = 384):
        self.model_id = model_id
        self.dimension = dimension
        self.supports_text = False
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


def test_rest_text_search_on_image_only_collection_returns_400(isolated_env: Path):
    register_embedding_provider(_ImageOnlyTestProvider("facebook/dinov2-small", dimension=384))
    img_path = isolated_env / "sample.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(img_path)

    with TestClient(app) as client:
        assert (
            client.post(
                "/collections",
                json={"collection_id": "dino_coll", "embedding_model_id": "facebook/dinov2-small"},
            ).status_code
            == 201
        )

        # Even when empty, text search on an image-only collection must return 400
        empty_res = client.post(
            "/collections/dino_coll/search",
            json={"query_text": "red shirt"},
        )
        assert empty_res.status_code == 400
        assert "text" in empty_res.json()["detail"].lower()

        # After ingesting an image item, text search must still return 400
        assert (
            client.post(
                "/collections/dino_coll/items",
                json={"items": [{"item_id": "item_1", "image_path": str(img_path)}]},
            ).status_code
            == 200
        )
        populated_res = client.post(
            "/collections/dino_coll/search",
            json={"query_text": "red shirt"},
        )
        assert populated_res.status_code == 400
        assert "text" in populated_res.json()["detail"].lower()


def test_rest_fine_tune_on_image_only_collection_returns_400(isolated_env: Path):
    register_embedding_provider(_ImageOnlyTestProvider("facebook/dinov2-small", dimension=384))
    img_path = isolated_env / "sample.png"
    Image.new("RGB", (16, 16), color=(0, 255, 0)).save(img_path)

    with TestClient(app) as client:
        assert (
            client.post(
                "/collections",
                json={"collection_id": "dino_ft", "embedding_model_id": "facebook/dinov2-small"},
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/collections/dino_ft/items",
                json={"items": [{"item_id": "item_1", "image_path": str(img_path)}]},
            ).status_code
            == 200
        )

        ft_res = client.post(
            "/collections/dino_ft/active-learning/fine-tune",
            json={"training_pairs": [{"item_id": "item_1", "text": "green jacket"}]},
        )
        assert ft_res.status_code == 400
        detail = ft_res.json()["detail"].lower()
        assert "text" in detail
        assert "unsupported" in detail or "not support" in detail


@pytest.mark.anyio
async def test_mcp_modality_guard_and_bound_provider_ingestion_and_visual_search(isolated_env: Path):
    import json
    from mcp_server import server

    register_embedding_provider(_ImageOnlyTestProvider("facebook/dinov2-small", dimension=384))
    coll = collection_manager.create_collection(
        "mcp_dino_coll",
        embedding_model_id="facebook/dinov2-small",
    )
    assert coll.dimension == 384

    # 1. Text search against empty or populated image-only collection returns structured capability error
    res_empty_txt = await server.call_tool(
        "semantic_text_search",
        {"collection_id": "mcp_dino_coll", "query_text": "blue jacket"},
    )
    data_empty_txt = json.loads(res_empty_txt.content[0].text)
    assert data_empty_txt["status"] == "error"
    assert data_empty_txt["error_type"] == "unsupported_modality"
    assert data_empty_txt["supports_text"] is False
    assert data_empty_txt["embedding_model_id"] == "facebook/dinov2-small"
    assert data_empty_txt["results"] == []

    # 2. Ingest images via MCP using collection's 384-d image-only provider
    red_img = isolated_env / "red.png"
    blue_img = isolated_env / "blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    ingest_res = await server.call_tool(
        "ingest_items",
        {
            "collection_id": "mcp_dino_coll",
            "items": [
                {"item_id": "sku_red", "image_path": str(red_img), "metadata": {"color": "red"}},
                {"item_id": "sku_blue", "image_path": str(blue_img), "metadata": {"color": "blue"}},
            ],
        },
    )
    ingest_data = json.loads(ingest_res.content[0].text)
    assert ingest_data["status"] == "success"
    assert ingest_data["ingested_count"] == 2

    # 3. Visual search with metadata_filter via MCP using collection's 384-d image-only provider
    vis_res = await server.call_tool(
        "visual_search",
        {
            "collection_id": "mcp_dino_coll",
            "image_path": str(red_img),
            "top_k": 5,
            "metadata_filter": {"color": "blue"},
        },
    )
    vis_data = json.loads(vis_res.content[0].text)
    assert vis_data["status"] == "success"
    assert len(vis_data["results"]) == 1
    assert vis_data["results"][0]["item_id"] == "sku_blue"

    # 4. Text search after ingestion still returns structured capability error
    res_pop_txt = await server.call_tool(
        "semantic_text_search",
        {"collection_id": "mcp_dino_coll", "query_text": "red shirt"},
    )
    data_pop_txt = json.loads(res_pop_txt.content[0].text)
    assert data_pop_txt["status"] == "error"
    assert data_pop_txt["error_type"] == "unsupported_modality"
    assert data_pop_txt["supports_text"] is False


def test_end_to_end_visual_search_uncertainty_sampling_and_metadata_filtering_across_dual_and_image_only_providers(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    import json
    import torch
    import core.hf_providers as hf_providers

    # Ensure built-in providers start unloaded and use deterministic mocked HF weights at the boundary
    siglip = model_registry.resolve_embedding_provider("google/siglip-base-patch16-224")
    dinov2 = model_registry.resolve_embedding_provider("facebook/dinov2-small")
    siglip.unload()
    dinov2.unload()

    class DummyParam:
        requires_grad = True

    class DummyHFProcessor:
        def __call__(self, images=None, text=None, return_tensors="pt", padding=True):
            if images is not None:
                arr = np.asarray(images, dtype=np.float32)
                mean_rgb = arr.mean(axis=(0, 1))
                return {"pixel_values": torch.tensor(mean_rgb, dtype=torch.float32).unsqueeze(0)}
            lowered = str(text[0]).lower()
            token = 0 if "red" in lowered else (1 if "green" in lowered else 2)
            return {"input_ids": torch.tensor([[token]], dtype=torch.long)}

    class DummyDualModel:
        def __init__(self, dim: int):
            self.dim = dim

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return [DummyParam()]

        def get_image_features(self, pixel_values, **kwargs):
            vec = torch.zeros((1, self.dim), dtype=torch.float32)
            vec[0, :3] = pixel_values[0]
            return vec

        def get_text_features(self, input_ids, **kwargs):
            vec = torch.zeros((1, self.dim), dtype=torch.float32)
            vec[0, int(input_ids[0, 0].item())] = 1.0
            return vec

    class DummyVisionOutput:
        def __init__(self, vec):
            self.pooler_output = vec

    class DummyVisionModel:
        def __init__(self, dim: int):
            self.dim = dim

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return [DummyParam()]

        def __call__(self, pixel_values, **kwargs):
            vec = torch.zeros((1, self.dim), dtype=torch.float32)
            vec[0, :3] = pixel_values[0]
            return DummyVisionOutput(vec)

    monkeypatch.setattr(hf_providers.AutoProcessor, "from_pretrained", lambda *a, **kw: DummyHFProcessor())
    monkeypatch.setattr(
        hf_providers.AutoModel,
        "from_pretrained",
        lambda name, **kw: DummyVisionModel(384) if "dinov2" in name else DummyDualModel(768),
    )

    red_img = isolated_env / "red.png"
    mix_img = isolated_env / "mix.png"
    blue_img = isolated_env / "blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(150, 150, 0)).save(mix_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    with TestClient(app) as client:
        for cid, model_id, expected_dim in (
            ("dual_siglip", "google/siglip-base-patch16-224", 768),
            ("img_dinov2", "facebook/dinov2-small", 384),
        ):
            create_res = client.post(
                "/collections",
                json={"collection_id": cid, "embedding_model_id": model_id},
            )
            assert create_res.status_code == 201
            assert create_res.json()["dimension"] == expected_dim

            ingest_res = client.post(
                f"/collections/{cid}/items",
                json={
                    "items": [
                        {"item_id": "item_red", "image_path": str(red_img), "metadata": {"color": "red", "price": 120}},
                        {"item_id": "item_mix", "image_path": str(mix_img), "metadata": {"color": "olive", "price": 80}},
                        {"item_id": "item_blue", "image_path": str(blue_img), "metadata": {"color": "blue", "price": 50}},
                    ]
                },
            )
            assert ingest_res.status_code == 200
            assert ingest_res.json()["ingested_count"] == 3

            # Visual search + metadata filter works on both dual-encoder and image-only collections
            buf = io.BytesIO()
            Image.new("RGB", (16, 16), color=(255, 0, 0)).save(buf, format="PNG")
            vis_res = client.post(
                f"/collections/{cid}/search",
                files={"file": ("query.png", buf.getvalue(), "image/png")},
                data={"top_k": "3", "filter": json.dumps({"price": {"$lte": 100}})},
            )
            assert vis_res.status_code == 200
            vis_ids = [r["item_id"] for r in vis_res.json()["results"]]
            assert "item_red" not in vis_ids
            assert vis_ids[0] == "item_mix"

            # Uncertainty sampling works on both collections
            sample_res = client.post(
                f"/collections/{cid}/active-learning/sample",
                json={"sample_size": 2, "k_clusters": 2},
            )
            assert sample_res.status_code == 200
            assert sample_res.json()["sample_size"] == 2
            assert all("metadata" in s for s in sample_res.json()["samples"])

        # Text search succeeds on dual-encoder collection and returns 400 on image-only collection
        dual_txt = client.post(
            "/collections/dual_siglip/search",
            json={"query_text": "blue jacket", "top_k": 1},
        )
        assert dual_txt.status_code == 200
        assert dual_txt.json()["results"][0]["item_id"] == "item_blue"

        dino_txt = client.post(
            "/collections/img_dinov2/search",
            json={"query_text": "blue jacket", "top_k": 1},
        )
        assert dino_txt.status_code == 400

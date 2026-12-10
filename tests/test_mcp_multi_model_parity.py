from collections import OrderedDict
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import (
    EmbeddingProvider,
    VisionEnricher,
    model_registry,
    register_embedding_provider,
    register_vision_enricher,
)
from mcp_server import server


class _TestDualProvider(EmbeddingProvider):
    def __init__(self, model_id: str = "vendor/siglip-test", dimension: int = 768):
        self.model_id = model_id
        self.dimension = dimension
        self.supports_text = True
        self.trust_remote_code = False
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def embed_image(self, image: Any) -> np.ndarray:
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


class _TestImageOnlyProvider(EmbeddingProvider):
    def __init__(self, model_id: str = "facebook/dinov2-test", dimension: int = 384):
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

    def embed_image(self, image: Any) -> np.ndarray:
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


class _TestVisionEnricher(VisionEnricher):
    def __init__(
        self,
        model_id: str = "vendor/enricher-test",
        available: bool = True,
        reason: str | None = None,
        output: Dict[str, Any] | None = None,
    ):
        self.model_id = model_id
        self.trust_remote_code = False
        self._available = available
        self._reason = reason
        self._output = output or {"tags": ["sneaker"], "caption": "blue sneaker", "ocr_text": "SKU-9"}
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def check_availability(self) -> tuple[bool, str | None]:
        return self._available, self._reason

    def enrich_image(self, image: Any) -> Dict[str, Any]:
        return dict(self._output)


@pytest.fixture
def isolated_mcp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    monkeypatch.setattr(model_registry, "_enrichers", dict(model_registry._enrichers))
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict(model_registry._loaded_lru))
    return tmp_path


@pytest.mark.anyio
async def test_mcp_list_models_exposes_embedding_providers_and_vision_enrichers(
    isolated_mcp_env: Path,
):
    register_embedding_provider(_TestDualProvider("vendor/siglip-test", dimension=768))
    register_embedding_provider(_TestImageOnlyProvider("facebook/dinov2-test", dimension=384))
    register_vision_enricher(_TestVisionEnricher("vendor/enricher-test"))

    tools = await server.list_tools()
    assert "list_models" in {t.name for t in tools}

    res = await server.call_tool("list_models", {})
    assert not res.is_error
    payload = json.loads(res.content[0].text)
    assert payload["status"] == "success"
    assert payload["default_embedding_model"] == "openai/clip-vit-base-patch32"

    by_id = {m["model_id"]: m for m in payload["models"]}
    assert by_id["vendor/siglip-test"]["kind"] == "embedding"
    assert by_id["vendor/siglip-test"]["dimension"] == 768
    assert by_id["vendor/siglip-test"]["supports_text"] is True
    assert by_id["facebook/dinov2-test"]["kind"] == "embedding"
    assert by_id["facebook/dinov2-test"]["dimension"] == 384
    assert by_id["facebook/dinov2-test"]["supports_text"] is False
    assert by_id["vendor/enricher-test"]["kind"] == "vision_enricher"
    assert by_id["vendor/enricher-test"]["available"] is True


@pytest.mark.anyio
async def test_mcp_create_collection_binds_embedding_and_enricher_and_validates_inputs(
    isolated_mcp_env: Path,
):
    register_embedding_provider(_TestDualProvider("vendor/siglip-test", dimension=768))
    register_embedding_provider(_TestImageOnlyProvider("facebook/dinov2-test", dimension=384))
    register_vision_enricher(_TestVisionEnricher("vendor/enricher-test", available=True))
    register_vision_enricher(
        _TestVisionEnricher("vendor/enricher-unavailable", available=False, reason="weights missing")
    )

    tools = await server.list_tools()
    assert "create_collection" in {t.name for t in tools}

    # 1. Default CLIP binding
    default_res = await server.call_tool(
        "create_collection",
        {"collection_id": "default_coll", "description": "Default catalog"},
    )
    default_data = json.loads(default_res.content[0].text)
    assert default_data["status"] == "success"
    assert default_data["collection_id"] == "default_coll"
    assert default_data["embedding_model_id"] == "openai/clip-vit-base-patch32"
    assert default_data["dimension"] == 512
    assert default_data["supports_text"] is True
    assert default_data["vision_enricher_id"] is None

    # 2. Custom image-only + vision enricher binding
    custom_res = await server.call_tool(
        "create_collection",
        {
            "collection_id": "dino_enriched",
            "embedding_model_id": "facebook/dinov2-test",
            "vision_enricher_id": "vendor/enricher-test",
            "metadata": {"domain": "footwear"},
        },
    )
    custom_data = json.loads(custom_res.content[0].text)
    assert custom_data["status"] == "success"
    assert custom_data["embedding_model_id"] == "facebook/dinov2-test"
    assert custom_data["dimension"] == 384
    assert custom_data["supports_text"] is False
    assert custom_data["vision_enricher_id"] == "vendor/enricher-test"

    # 3. Unknown embedding_model_id, unknown/unavailable vision_enricher_id, duplicate collection_id
    bad_model = json.loads(
        (
            await server.call_tool(
                "create_collection",
                {"collection_id": "bad_model", "embedding_model_id": "vendor/missing"},
            )
        ).content[0].text
    )
    assert bad_model["status"] == "error"
    assert bad_model["error_type"] == "validation_error"
    assert "unknown" in bad_model["error"].lower()

    bad_enricher = json.loads(
        (
            await server.call_tool(
                "create_collection",
                {"collection_id": "bad_enricher", "vision_enricher_id": "vendor/missing-enricher"},
            )
        ).content[0].text
    )
    assert bad_enricher["status"] == "error"
    assert bad_enricher["error_type"] == "validation_error"

    unavail_enricher = json.loads(
        (
            await server.call_tool(
                "create_collection",
                {"collection_id": "unavail_enricher", "vision_enricher_id": "vendor/enricher-unavailable"},
            )
        ).content[0].text
    )
    assert unavail_enricher["status"] == "error"
    assert unavail_enricher["error_type"] == "validation_error"
    assert "unavailable" in unavail_enricher["error"].lower()

    dup_coll = json.loads(
        (
            await server.call_tool(
                "create_collection",
                {"collection_id": "dino_enriched"},
            )
        ).content[0].text
    )
    assert dup_coll["status"] == "error"
    assert dup_coll["error_type"] == "validation_error"
    assert "already exists" in dup_coll["error"].lower()


@pytest.mark.anyio
async def test_mcp_list_collections_and_searches_reflect_model_bindings_and_modality_guards(
    isolated_mcp_env: Path,
):
    from PIL import Image

    register_embedding_provider(_TestDualProvider("vendor/siglip-test", dimension=768))
    register_embedding_provider(_TestImageOnlyProvider("facebook/dinov2-test", dimension=384))
    register_vision_enricher(_TestVisionEnricher("vendor/enricher-test", available=True))

    await server.call_tool(
        "create_collection",
        {
            "collection_id": "dual_768",
            "embedding_model_id": "vendor/siglip-test",
            "vision_enricher_id": "vendor/enricher-test",
        },
    )
    await server.call_tool(
        "create_collection",
        {
            "collection_id": "img_only_384",
            "embedding_model_id": "facebook/dinov2-test",
        },
    )

    # 1. list_collections reflects embedding_model_id, dimension, vision_enricher_id, and supports_text
    list_res = await server.call_tool("list_collections", {})
    by_id = {c["collection_id"]: c for c in json.loads(list_res.content[0].text)}
    assert by_id["dual_768"]["embedding_model_id"] == "vendor/siglip-test"
    assert by_id["dual_768"]["dimension"] == 768
    assert by_id["dual_768"]["vision_enricher_id"] == "vendor/enricher-test"
    assert by_id["dual_768"]["supports_text"] is True

    assert by_id["img_only_384"]["embedding_model_id"] == "facebook/dinov2-test"
    assert by_id["img_only_384"]["dimension"] == 384
    assert by_id["img_only_384"]["vision_enricher_id"] is None
    assert by_id["img_only_384"]["supports_text"] is False

    # 2. Empty dual-modal semantic_text_search and visual_search reflect model bindings
    empty_txt = json.loads(
        (
            await server.call_tool(
                "semantic_text_search",
                {"collection_id": "dual_768", "query_text": "blue"},
            )
        ).content[0].text
    )
    assert empty_txt["status"] == "success"
    assert empty_txt["embedding_model_id"] == "vendor/siglip-test"
    assert empty_txt["dimension"] == 768
    assert empty_txt["vision_enricher_id"] == "vendor/enricher-test"
    assert empty_txt["supports_text"] is True

    empty_vis = json.loads(
        (
            await server.call_tool(
                "visual_search",
                {"collection_id": "img_only_384", "image_path": str(isolated_mcp_env / "unused.png")},
            )
        ).content[0].text
    )
    assert empty_vis["status"] == "success"
    assert empty_vis["embedding_model_id"] == "facebook/dinov2-test"
    assert empty_vis["dimension"] == 384
    assert empty_vis["vision_enricher_id"] is None
    assert empty_vis["supports_text"] is False

    # 3. Ingest items and verify populated visual_search and semantic_text_search reflect bindings
    blue_img = isolated_mcp_env / "blue.png"
    red_img = isolated_mcp_env / "red.png"
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)

    for cid in ("dual_768", "img_only_384"):
        ing = json.loads(
            (
                await server.call_tool(
                    "ingest_items",
                    {
                        "collection_id": cid,
                        "items": [
                            {"item_id": "sku_blue", "image_path": str(blue_img)},
                            {"item_id": "sku_red", "image_path": str(red_img)},
                        ],
                    },
                )
            ).content[0].text
        )
        assert ing["status"] == "success"
        assert ing["ingested_count"] == 2

    pop_txt = json.loads(
        (
            await server.call_tool(
                "semantic_text_search",
                {"collection_id": "dual_768", "query_text": "blue shoe", "top_k": 1},
            )
        ).content[0].text
    )
    assert pop_txt["status"] == "success"
    assert pop_txt["embedding_model_id"] == "vendor/siglip-test"
    assert pop_txt["dimension"] == 768
    assert pop_txt["vision_enricher_id"] == "vendor/enricher-test"
    assert pop_txt["supports_text"] is True
    assert pop_txt["results"][0]["item_id"] == "sku_blue"

    pop_vis = json.loads(
        (
            await server.call_tool(
                "visual_search",
                {"collection_id": "img_only_384", "image_path": str(red_img), "top_k": 1},
            )
        ).content[0].text
    )
    assert pop_vis["status"] == "success"
    assert pop_vis["embedding_model_id"] == "facebook/dinov2-test"
    assert pop_vis["dimension"] == 384
    assert pop_vis["vision_enricher_id"] is None
    assert pop_vis["supports_text"] is False
    assert pop_vis["results"][0]["item_id"] == "sku_red"

    # 4. Modality violation on image-only collection returns structured capability error
    mod_err = json.loads(
        (
            await server.call_tool(
                "semantic_text_search",
                {"collection_id": "img_only_384", "query_text": "red shoe"},
            )
        ).content[0].text
    )
    assert mod_err["status"] == "error"
    assert mod_err["error_type"] == "unsupported_modality"
    assert mod_err["embedding_model_id"] == "facebook/dinov2-test"
    assert mod_err["dimension"] == 384
    assert mod_err["supports_text"] is False


@pytest.mark.anyio
async def test_mcp_ingest_items_enriches_metadata_with_caller_precedence_and_fault_tolerance(
    isolated_mcp_env: Path, monkeypatch: pytest.MonkeyPatch
):
    import time
    from PIL import Image

    class _FaultyOrSlowEnricher(_TestVisionEnricher):
        def __init__(self, mode: str = "ok"):
            super().__init__(
                model_id=f"vendor/enricher-{mode}",
                output={
                    "tags": ["sneaker", "footwear"],
                    "caption": "a running sneaker",
                    "ocr_text": "RUN-42",
                },
            )
            self.mode = mode

        def enrich_image(self, image: Any) -> Dict[str, Any]:
            if self.mode == "error":
                raise RuntimeError("enricher crashed")
            if self.mode == "slow":
                time.sleep(0.25)
            return super().enrich_image(image)

    register_embedding_provider(_TestImageOnlyProvider("facebook/dinov2-test", dimension=384))
    register_vision_enricher(_FaultyOrSlowEnricher("ok"))
    register_vision_enricher(_FaultyOrSlowEnricher("error"))
    register_vision_enricher(_FaultyOrSlowEnricher("slow"))

    red_img = isolated_mcp_env / "red.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)

    # 1. Enriched collection merges extracted fields without overwriting caller keys
    await server.call_tool(
        "create_collection",
        {
            "collection_id": "enriched_ok",
            "embedding_model_id": "facebook/dinov2-test",
            "vision_enricher_id": "vendor/enricher-ok",
        },
    )
    ok_res = json.loads(
        (
            await server.call_tool(
                "ingest_items",
                {
                    "collection_id": "enriched_ok",
                    "items": [
                        {
                            "item_id": "sku_1",
                            "image_path": str(red_img),
                            "metadata": {"caption": "caller caption", "price": 120},
                        }
                    ],
                },
            )
        ).content[0].text
    )
    assert ok_res["status"] == "success"
    assert ok_res["ingested_count"] == 1
    assert ok_res["vision_enricher_id"] == "vendor/enricher-ok"
    assert ok_res["warnings"] == []

    search_res = json.loads(
        (
            await server.call_tool(
                "visual_search",
                {"collection_id": "enriched_ok", "image_path": str(red_img), "top_k": 1},
            )
        ).content[0].text
    )
    meta = search_res["results"][0]["metadata"]
    assert meta["caption"] == "caller caption"
    assert meta["tags"] == ["sneaker", "footwear"]
    assert meta["ocr_text"] == "RUN-42"
    assert meta["price"] == 120

    # 2. Enricher exception surfaces non-fatal enrichment_warnings and still indexes item
    await server.call_tool(
        "create_collection",
        {
            "collection_id": "enriched_err",
            "embedding_model_id": "facebook/dinov2-test",
            "vision_enricher_id": "vendor/enricher-error",
        },
    )
    err_res = json.loads(
        (
            await server.call_tool(
                "ingest_items",
                {
                    "collection_id": "enriched_err",
                    "items": [{"item_id": "sku_err", "image_path": str(red_img), "metadata": {"color": "red"}}],
                },
            )
        ).content[0].text
    )
    assert err_res["status"] == "success"
    assert err_res["ingested_count"] == 1
    assert len(err_res["warnings"]) == 1
    assert err_res["warnings"][0]["item_id"] == "sku_err"
    assert err_res["warnings"][0]["warning_type"] == "RuntimeError"

    # 3. Enricher timeout surfaces timeout warning without blocking indexing
    monkeypatch.setenv("VISION_TRANSFER_ENRICHER_TIMEOUT_SECONDS", "0.05")
    await server.call_tool(
        "create_collection",
        {
            "collection_id": "enriched_slow",
            "embedding_model_id": "facebook/dinov2-test",
            "vision_enricher_id": "vendor/enricher-slow",
        },
    )
    slow_res = json.loads(
        (
            await server.call_tool(
                "ingest_items",
                {
                    "collection_id": "enriched_slow",
                    "items": [{"item_id": "sku_slow", "image_path": str(red_img)}],
                },
            )
        ).content[0].text
    )
    assert slow_res["status"] == "success"
    assert slow_res["ingested_count"] == 1
    assert len(slow_res["warnings"]) == 1
    assert slow_res["warnings"][0]["warning_type"] == "timeout"

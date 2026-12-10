from collections import OrderedDict
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from core.mirage_enricher import MIRAGE_MODEL_ID, MirageVisionEnricher
from core.model_registry import model_registry
from main import app


class FakeMirageRuntime:
    def __init__(self, response: Any):
        self.response = response
        self.calls = 0

    def infer(self, image: Any, prompt: str) -> Any:
        self.calls += 1
        return self.response


def test_mirage_enricher_normalizes_single_pass_perception_output():
    runtime = FakeMirageRuntime(
        {
            "objects": ["  Sneaker ", "shoeLace", "sneaker", "", None],
            "ocr_text": "  AIR-90 \n",
            "scene_description": "  Red running sneaker on studio table  ",
        }
    )
    enricher = MirageVisionEnricher(runtime_loader=lambda: runtime)
    assert enricher.model_id == "cactus-compute/mirage-22m"
    assert enricher.is_loaded is False

    enricher.load()
    assert enricher.is_loaded is True

    img = Image.new("RGB", (16, 16), color="red")
    metadata = enricher.enrich_image(img)

    assert runtime.calls == 1
    assert metadata == {
        "objects": ["sneaker", "shoelace"],
        "ocr_text": "AIR-90",
        "scene_description": "Red running sneaker on studio table",
    }

    enricher.unload()
    assert enricher.is_loaded is False


def test_mirage_enricher_normalizes_json_string_and_alias_fields():
    runtime = FakeMirageRuntime(
        '```json\n{"detected_objects": ["Backpack", "Zipper", "backpack"], "ocr": "  SKU-77  ", "caption": " canvas backpack "}\n```'
    )
    enricher = MirageVisionEnricher(runtime_loader=lambda: runtime)
    metadata = enricher.enrich_image(Image.new("RGB", (16, 16), color="blue"))

    assert metadata == {
        "objects": ["backpack", "zipper"],
        "ocr_text": "SKU-77",
        "scene_description": "canvas backpack",
    }


@pytest.fixture
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def test_get_models_surfaces_mirage_unavailable_status_without_runtime(
    isolated_app: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("VISION_TRANSFER_MIRAGE_MODEL_PATH", raising=False)

    with TestClient(app) as client:
        res = client.get("/models")
        assert res.status_code == 200
        by_id = {m["model_id"]: m for m in res.json()["models"]}
        assert MIRAGE_MODEL_ID in by_id
        mirage_entry = by_id[MIRAGE_MODEL_ID]
        assert mirage_entry["kind"] == "vision_enricher"
        assert mirage_entry["loaded"] is False
        assert mirage_entry["available"] is False
        assert isinstance(mirage_entry["unavailable_reason"], str)
        assert mirage_entry["unavailable_reason"] != ""


def test_create_collection_rejects_unavailable_mirage_and_accepts_available_runtime(
    isolated_app: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("VISION_TRANSFER_MIRAGE_MODEL_PATH", raising=False)

    with TestClient(app) as client:
        rejected = client.post(
            "/collections",
            json={
                "collection_id": "mirage_blocked",
                "vision_enricher_id": MIRAGE_MODEL_ID,
            },
        )
        assert rejected.status_code == 400
        detail = rejected.json()["detail"].lower()
        assert "unavailable" in detail or "not installed" in detail
        assert not (isolated_app / "storage" / "collections" / "mirage_blocked").exists()

        # Register an available Mirage enricher backed by a fake runtime
        model_registry.register_vision_enricher(
            MirageVisionEnricher(
                runtime_loader=lambda: FakeMirageRuntime(
                    {"objects": ["mug"], "ocr_text": "MUG-1", "scene_description": "ceramic mug"}
                )
            )
        )
        models_res = client.get("/models")
        assert models_res.status_code == 200
        by_id = {m["model_id"]: m for m in models_res.json()["models"]}
        assert by_id[MIRAGE_MODEL_ID]["available"] is True
        assert by_id[MIRAGE_MODEL_ID]["unavailable_reason"] is None

        accepted = client.post(
            "/collections",
            json={
                "collection_id": "mirage_ready",
                "vision_enricher_id": MIRAGE_MODEL_ID,
            },
        )
        assert accepted.status_code == 201
        assert accepted.json()["vision_enricher_id"] == MIRAGE_MODEL_ID


def test_end_to_end_mirage_enrichment_and_metadata_filtered_search(
    isolated_app: Path, monkeypatch: pytest.MonkeyPatch
):
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda image: vec)
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)

    class ColorKeyedMirageRuntime:
        def infer(self, image: Any, prompt: str) -> Any:
            r, g, b = image.getpixel((0, 0))
            if r > 200 and g < 50:
                return {
                    "objects": ["Sneaker", "Laces"],
                    "ocr_text": "AIR-90",
                    "scene_description": "red running sneaker",
                }
            if b > 200 and r < 50:
                return {
                    "objects": ["Mug", "Handle"],
                    "ocr_text": "BREW-22",
                    "scene_description": "blue ceramic mug",
                }
            return {
                "objects": ["Boot", "Laces"],
                "ocr_text": "TRAIL-7",
                "scene_description": "green leather boot",
            }

    model_registry.register_vision_enricher(
        MirageVisionEnricher(runtime_loader=lambda: ColorKeyedMirageRuntime())
    )

    sneaker_path = isolated_app / "sneaker.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(sneaker_path)

    mug_buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(mug_buf, format="PNG")
    boot_buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(0, 255, 0)).save(boot_buf, format="PNG")

    with TestClient(app) as client:
        assert (
            client.post(
                "/collections",
                json={
                    "collection_id": "mirage_catalog",
                    "vision_enricher_id": MIRAGE_MODEL_ID,
                },
            ).status_code
            == 201
        )

        # JSON ingestion
        json_res = client.post(
            "/collections/mirage_catalog/items",
            json={
                "items": [
                    {
                        "item_id": "sku_sneaker",
                        "image_path": str(sneaker_path),
                        "metadata": {"price": 120},
                    }
                ]
            },
        )
        assert json_res.status_code == 200
        assert json_res.json()["warnings"] == []

        # Multipart upload ingestion (with caller precedence on sku_boot)
        upload_res = client.post(
            "/collections/mirage_catalog/items/upload",
            files=[
                ("files", ("mug.png", mug_buf.getvalue(), "image/png")),
                ("files", ("boot.png", boot_buf.getvalue(), "image/png")),
            ],
            data={
                "item_ids": json.dumps(["sku_mug", "sku_boot"]),
                "metadata": json.dumps({"category": "catalog"}),
            },
        )
        assert upload_res.status_code == 200
        assert upload_res.json()["warnings"] == []

        # Filter by normalized object label directly
        res_sneaker = client.post(
            "/collections/mirage_catalog/search",
            json={"query_text": "product", "top_k": 5, "filter": {"objects": "sneaker"}},
        )
        assert res_sneaker.status_code == 200
        assert [r["item_id"] for r in res_sneaker.json()["results"]] == ["sku_sneaker"]

        # Filter using $contains on list-valued objects field
        res_laces = client.post(
            "/collections/mirage_catalog/search",
            json={"query_text": "product", "top_k": 5, "filter": {"objects": {"$contains": "laces"}}},
        )
        assert res_laces.status_code == 200
        assert {r["item_id"] for r in res_laces.json()["results"]} == {"sku_sneaker", "sku_boot"}

        # Filter using $in against list-valued objects field
        res_in = client.post(
            "/collections/mirage_catalog/search",
            json={"query_text": "product", "top_k": 5, "filter": {"objects": {"$in": ["mug", "hat"]}}},
        )
        assert res_in.status_code == 200
        assert [r["item_id"] for r in res_in.json()["results"]] == ["sku_mug"]

        # Filter by OCR text and scene_description
        res_ocr = client.post(
            "/collections/mirage_catalog/search",
            json={"query_text": "product", "top_k": 5, "filter": {"ocr_text": "BREW-22"}},
        )
        assert res_ocr.status_code == 200
        assert [r["item_id"] for r in res_ocr.json()["results"]] == ["sku_mug"]

        res_scene = client.post(
            "/collections/mirage_catalog/search",
            json={
                "query_text": "product",
                "top_k": 5,
                "filter": {"scene_description": "green leather boot"},
            },
        )
        assert res_scene.status_code == 200
        assert [r["item_id"] for r in res_scene.json()["results"]] == ["sku_boot"]


def test_mirage_optional_cactus_package_and_weights_path_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    enricher = MirageVisionEnricher()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "cactus" else None)
    monkeypatch.delenv("VISION_TRANSFER_MIRAGE_MODEL_PATH", raising=False)

    available, reason = enricher.check_availability()
    assert available is False
    assert reason is not None and "VISION_TRANSFER_MIRAGE_MODEL_PATH" in reason

    weights_dir = tmp_path / "mirage-22m"
    weights_dir.mkdir()
    monkeypatch.setenv("VISION_TRANSFER_MIRAGE_MODEL_PATH", str(weights_dir))

    available_after, reason_after = enricher.check_availability()
    assert available_after is True
    assert reason_after is None

    fake_cactus = types.SimpleNamespace(
        cactus_init=lambda path: {"weights": path},
        cactus_complete=lambda handle, prompt, image=None: {
            "objects": ["Watch"],
            "ocr_text": "CHRONO",
            "scene_description": f"loaded from {handle['weights']}",
        },
    )
    monkeypatch.setitem(sys.modules, "cactus", fake_cactus)

    enriched = enricher.enrich_image(Image.new("RGB", (8, 8), color="black"))
    assert enriched == {
        "objects": ["watch"],
        "ocr_text": "CHRONO",
        "scene_description": f"loaded from {weights_dir}",
    }

from collections import OrderedDict
import io
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import (
    ModelRegistry,
    UnknownModelError,
    VisionEnricher,
    model_registry,
    register_vision_enricher,
)
from main import app


class FakeVisionEnricher(VisionEnricher):
    def __init__(
        self,
        model_id: str = "vendor/fake-enricher",
        trust_remote_code: bool = False,
        output: Dict[str, Any] | None = None,
    ):
        self.model_id = model_id
        self.trust_remote_code = trust_remote_code
        self._output = output or {
            "tags": ["sneaker", "footwear"],
            "caption": "a running shoe",
            "ocr_text": "RUN-42",
        }
        self._loaded = False
        self.load_calls = 0
        self.unload_calls = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        self._loaded = False

    def enrich_image(self, image: Any) -> Dict[str, Any]:
        return dict(self._output)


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
    monkeypatch.setattr(model_registry, "_enrichers", dict(model_registry._enrichers))
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict(model_registry._loaded_lru))
    return tmp_path


def test_register_and_list_vision_enricher_in_registry_and_models_endpoint(
    isolated_env: Path,
):
    registry = ModelRegistry(max_loaded_models=1)
    enricher = FakeVisionEnricher(model_id="vendor/mirage-test", trust_remote_code=True)

    registry.register_vision_enricher(enricher)
    assert enricher.trust_remote_code is False
    assert registry.list_models() == [
        {
            "model_id": "vendor/mirage-test",
            "kind": "vision_enricher",
            "loaded": False,
            "is_default": False,
            "trust_remote_code": False,
        }
    ]

    with pytest.raises(UnknownModelError):
        registry.resolve_vision_enricher("vendor/missing-enricher")

    loaded = registry.get_vision_enricher("vendor/mirage-test")
    assert loaded is enricher
    assert loaded.is_loaded is True
    assert loaded.load_calls == 1
    assert registry.list_models()[0]["loaded"] is True

    # Registering a second enricher under max_loaded_models=1 evicts the first on load
    enricher_2 = FakeVisionEnricher(model_id="vendor/mirage-test-2")
    registry.register_vision_enricher(enricher_2)
    registry.get_vision_enricher("vendor/mirage-test-2")
    assert enricher.is_loaded is False
    assert enricher.unload_calls == 1
    assert enricher_2.is_loaded is True

    # Global hook surfaces enricher via GET /models
    global_enricher = FakeVisionEnricher(model_id="vendor/global-enricher")
    register_vision_enricher(global_enricher)
    with TestClient(app) as client:
        res = client.get("/models")
        assert res.status_code == 200
        by_id = {m["model_id"]: m for m in res.json()["models"]}
        assert by_id["vendor/global-enricher"] == {
            "model_id": "vendor/global-enricher",
            "kind": "vision_enricher",
            "loaded": False,
            "is_default": False,
            "trust_remote_code": False,
        }


def test_create_collection_binds_persists_and_validates_vision_enricher_id(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    register_vision_enricher(FakeVisionEnricher(model_id="vendor/mirage-edge"))

    with TestClient(app) as client:
        # Unregistered vision_enricher_id is rejected with 400
        bad_res = client.post(
            "/collections",
            json={
                "collection_id": "bad_enricher_coll",
                "vision_enricher_id": "vendor/nonexistent-enricher",
            },
        )
        assert bad_res.status_code == 400
        assert "unknown" in bad_res.json()["detail"].lower()

        # Optional vision_enricher_id defaults to None
        plain_res = client.post(
            "/collections",
            json={"collection_id": "plain_coll"},
        )
        assert plain_res.status_code == 201
        assert plain_res.json()["vision_enricher_id"] is None

        # Valid vision_enricher_id is accepted and persisted
        enriched_res = client.post(
            "/collections",
            json={
                "collection_id": "enriched_coll",
                "vision_enricher_id": "vendor/mirage-edge",
            },
        )
        assert enriched_res.status_code == 201
        assert enriched_res.json()["vision_enricher_id"] == "vendor/mirage-edge"

        list_res = client.get("/collections")
        assert list_res.status_code == 200
        by_id = {c["collection_id"]: c for c in list_res.json()["collections"]}
        assert by_id["plain_coll"]["vision_enricher_id"] is None
        assert by_id["enriched_coll"]["vision_enricher_id"] == "vendor/mirage-edge"

    # Simulate restart and verify rehydration restores vision_enricher_id from config.json
    for coll in list(collection_manager._collections.values()):
        coll.close()
    monkeypatch.setattr(collection_manager, "_collections", {})

    with TestClient(app) as client_restarted:
        list_after = client_restarted.get("/collections")
        assert list_after.status_code == 200
        by_id_after = {c["collection_id"]: c for c in list_after.json()["collections"]}
        assert by_id_after["plain_coll"]["vision_enricher_id"] is None
        assert by_id_after["enriched_coll"]["vision_enricher_id"] == "vendor/mirage-edge"


def test_json_ingestion_enriches_metadata_with_caller_precedence(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda image: vec)
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)

    enricher = FakeVisionEnricher(
        model_id="vendor/mirage-json",
        output={
            "tags": ["sneaker", "red"],
            "caption": "enricher default caption",
            "ocr_text": "AIR-90",
        },
    )
    register_vision_enricher(enricher)

    img_path = isolated_env / "shoe.png"
    Image.new("RGB", (24, 24), color="red").save(img_path)

    with TestClient(app) as client:
        assert (
            client.post(
                "/collections",
                json={
                    "collection_id": "json_enriched",
                    "vision_enricher_id": "vendor/mirage-json",
                },
            ).status_code
            == 201
        )

        ingest_res = client.post(
            "/collections/json_enriched/items",
            json={
                "items": [
                    {
                        "item_id": "sku_with_caller_meta",
                        "image_path": str(img_path),
                        "metadata": {
                            "caption": "Caller Explicit Caption",
                            "price": 149,
                        },
                    },
                    {
                        "item_id": "sku_without_caller_meta",
                        "image_path": str(img_path),
                    },
                ]
            },
        )
        assert ingest_res.status_code == 200
        body = ingest_res.json()
        assert body["ingested_count"] == 2
        assert body["warnings"] == []

        search_res = client.post(
            "/collections/json_enriched/search",
            json={"query_text": "shoe", "top_k": 5},
        )
        assert search_res.status_code == 200
        results_by_id = {r["item_id"]: r["metadata"] for r in search_res.json()["results"]}

        assert results_by_id["sku_with_caller_meta"] == {
            "caption": "Caller Explicit Caption",
            "price": 149,
            "tags": ["sneaker", "red"],
            "ocr_text": "AIR-90",
        }
        assert results_by_id["sku_without_caller_meta"] == {
            "tags": ["sneaker", "red"],
            "caption": "enricher default caption",
            "ocr_text": "AIR-90",
        }


def test_multipart_upload_ingestion_enriches_metadata_with_caller_precedence(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda image: vec)
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)

    enricher = FakeVisionEnricher(
        model_id="vendor/mirage-upload",
        output={
            "tags": ["jacket", "outerwear"],
            "caption": "enricher jacket caption",
            "ocr_text": "ZIP-99",
        },
    )
    register_vision_enricher(enricher)

    buf1 = io.BytesIO()
    Image.new("RGB", (24, 24), color="blue").save(buf1, format="PNG")
    buf2 = io.BytesIO()
    Image.new("RGB", (24, 24), color="green").save(buf2, format="PNG")

    with TestClient(app) as client:
        assert (
            client.post(
                "/collections",
                json={
                    "collection_id": "upload_enriched",
                    "vision_enricher_id": "vendor/mirage-upload",
                },
            ).status_code
            == 201
        )

        upload_res = client.post(
            "/collections/upload_enriched/items/upload",
            files=[
                ("files", ("item1.png", buf1.getvalue(), "image/png")),
                ("files", ("item2.png", buf2.getvalue(), "image/png")),
            ],
            data={
                "item_ids": json.dumps(["up_01", "up_02"]),
                "group_id": "grp_jackets",
                "metadata": json.dumps({"caption": "Caller Upload Caption", "category": "jackets"}),
            },
        )
        assert upload_res.status_code == 200
        body = upload_res.json()
        assert body["status"] == "success"
        assert body["ingested_count"] == 2
        assert body["total_items"] == 2
        assert body["warnings"] == []

        search_res = client.post(
            "/collections/upload_enriched/search",
            json={"query_text": "jacket", "top_k": 5},
        )
        assert search_res.status_code == 200
        results_by_id = {r["item_id"]: r for r in search_res.json()["results"]}
        assert results_by_id["up_01"]["group_id"] == "grp_jackets"
        assert results_by_id["up_01"]["metadata"] == {
            "caption": "Caller Upload Caption",
            "category": "jackets",
            "tags": ["jacket", "outerwear"],
            "ocr_text": "ZIP-99",
        }
        assert results_by_id["up_02"]["metadata"] == {
            "caption": "Caller Upload Caption",
            "category": "jackets",
            "tags": ["jacket", "outerwear"],
            "ocr_text": "ZIP-99",
        }


def test_ingestion_continues_and_logs_warning_when_enricher_fails_or_times_out(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    from core.observability import reset_observability

    reset_observability()
    caplog.set_level(logging.INFO, logger="vision_transfer.observability")

    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda image: vec)
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)

    class FailingVisionEnricher(FakeVisionEnricher):
        def enrich_image(self, image: Any) -> Dict[str, Any]:
            raise RuntimeError("VLM inference boom")

    class SlowVisionEnricher(FakeVisionEnricher):
        def enrich_image(self, image: Any) -> Dict[str, Any]:
            time.sleep(0.25)
            return {"tags": ["too-late"]}

    register_vision_enricher(FailingVisionEnricher(model_id="vendor/failing-enricher"))
    register_vision_enricher(SlowVisionEnricher(model_id="vendor/slow-enricher"))
    monkeypatch.setenv("VISION_TRANSFER_ENRICHER_TIMEOUT_SECONDS", "0.02")

    img_path = isolated_env / "item.png"
    Image.new("RGB", (16, 16), color="red").save(img_path)

    with TestClient(app) as client:
        # 1. Exception during JSON ingestion
        assert (
            client.post(
                "/collections",
                json={
                    "collection_id": "fail_tolerant_json",
                    "vision_enricher_id": "vendor/failing-enricher",
                },
            ).status_code
            == 201
        )
        json_res = client.post(
            "/collections/fail_tolerant_json/items",
            json={
                "items": [
                    {
                        "item_id": "sku_resilient_json",
                        "image_path": str(img_path),
                        "metadata": {"category": "footwear"},
                    }
                ]
            },
        )
        assert json_res.status_code == 200
        json_body = json_res.json()
        assert json_body["ingested_count"] == 1
        assert json_body["total_items"] == 1
        assert json_body["failed_items"] == []
        assert len(json_body["warnings"]) == 1
        assert json_body["warnings"][0]["item_id"] == "sku_resilient_json"
        assert "boom" in json_body["warnings"][0]["warning"].lower()

        search_json = client.post(
            "/collections/fail_tolerant_json/search",
            json={"query_text": "footwear", "top_k": 5},
        )
        assert search_json.status_code == 200
        assert search_json.json()["results"][0]["item_id"] == "sku_resilient_json"
        assert search_json.json()["results"][0]["metadata"] == {"category": "footwear"}

        # 2. Timeout during multipart upload ingestion
        assert (
            client.post(
                "/collections",
                json={
                    "collection_id": "fail_tolerant_upload",
                    "vision_enricher_id": "vendor/slow-enricher",
                },
            ).status_code
            == 201
        )
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color="blue").save(buf, format="PNG")
        upload_res = client.post(
            "/collections/fail_tolerant_upload/items/upload",
            files=[("files", ("slow.png", buf.getvalue(), "image/png"))],
            data={
                "item_ids": json.dumps(["sku_resilient_upload"]),
                "metadata": json.dumps({"category": "apparel"}),
            },
        )
        assert upload_res.status_code == 200
        upload_body = upload_res.json()
        assert upload_body["ingested_count"] == 1
        assert upload_body["total_items"] == 1
        assert upload_body["failed_items"] == []
        assert len(upload_body["warnings"]) == 1
        assert upload_body["warnings"][0]["item_id"] == "sku_resilient_upload"
        assert upload_body["warnings"][0]["warning_type"] == "timeout"
        assert "timed out" in upload_body["warnings"][0]["warning"].lower()

        search_upload = client.post(
            "/collections/fail_tolerant_upload/search",
            json={"query_text": "apparel", "top_k": 5},
        )
        assert search_upload.status_code == 200
        assert search_upload.json()["results"][0]["item_id"] == "sku_resilient_upload"
        assert search_upload.json()["results"][0]["metadata"] == {"category": "apparel"}

        metrics_text = client.get("/metrics").text
        assert 'vision_transfer_ingestion_failures_total{collection_id="fail_tolerant_json"' not in metrics_text
        assert 'vision_transfer_ingestion_failures_total{collection_id="fail_tolerant_upload"' not in metrics_text

    warning_records = [
        rec
        for rec in caplog.records
        if rec.name == "vision_transfer.observability" and rec.levelno == logging.WARNING
    ]
    parsed_warnings = [json.loads(rec.getMessage()) for rec in warning_records]
    assert len(parsed_warnings) == 2
    assert {w["collection_id"] for w in parsed_warnings} == {
        "fail_tolerant_json",
        "fail_tolerant_upload",
    }
    assert all(w["event_name"] == "enrichment_warning" for w in parsed_warnings)





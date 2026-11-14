import io
import json
import logging
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import InferenceEngine, engine
from core.observability import (
    _redact_value,
    emit_event,
    get_metrics_registry,
    get_recent_events,
    render_prometheus_metrics,
)
from main import app


@pytest.fixture
def isolated_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)
    return tmp_path


def test_collection_creation_and_ingestion_emit_structured_events(isolated_service: Path, monkeypatch: pytest.MonkeyPatch):
    image_path = isolated_service / "demo.png"
    Image.new("RGB", (32, 32), color="blue").save(image_path)
    monkeypatch.setattr(engine, "get_embedding", lambda image: np.ones(512, dtype=np.float32))

    with TestClient(app) as client:
        create_response = client.post("/collections", json={"collection_id": "obs_catalog"})
        assert create_response.status_code == 201

        ingest_response = client.post(
            "/collections/obs_catalog/items",
            json={
                "items": [
                    {
                        "item_id": "shoe_blue_001",
                        "image_path": str(image_path),
                        "group_id": "shoe_blue",
                        "metadata": {"category": "footwear", "price": 120},
                    }
                ]
            },
        )
        assert ingest_response.status_code == 200

    events = get_recent_events()
    assert any(event["event_name"] == "collection_created" for event in events)
    assert any(event["event_name"] == "items_ingested" for event in events)

    for event in events:
        assert {"timestamp", "event_name", "request_id"}.issubset(event)
        assert json.loads(json.dumps(event)) == event
        if event["event_name"] in ("collection_created", "items_ingested"):
            assert "image" not in json.dumps(event).lower()


def test_metrics_registry_exposes_expected_names_and_redaction(isolated_service: Path):
    metrics_text = render_prometheus_metrics()
    assert "vision_transfer_requests_total" in metrics_text
    assert "vision_transfer_ingestion_failures_total" in metrics_text
    assert "vision_transfer_training_failures_total" in metrics_text
    assert "vision_transfer_collection_items" in metrics_text

    redacted = {
        "image_bytes": b"secret-bytes",
        "collection_id": "obs_catalog",
        "sensitive": {"token": "abc123"},
    }
    payload = json.dumps(_redact_value(redacted))
    assert "secret-bytes" not in payload.lower()
    assert "abc123" not in payload.lower()
    assert "[REDACTED]" in payload


def test_collection_creation_emits_structured_event_with_required_fields(
    isolated_service: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger="vision_transfer.observability")

    with TestClient(app) as client:
        res = client.post(
            "/collections",
            json={"collection_id": "obs_required_fields", "description": "Catalog"},
        )
        assert res.status_code == 201

    created_events = [
        e for e in get_recent_events() if e["event_name"] == "collection_created" and e.get("collection_id") == "obs_required_fields"
    ]
    assert len(created_events) == 1
    event = created_events[0]
    required = {
        "timestamp",
        "event_name",
        "request_id",
        "collection_id",
        "model_version",
        "adapter_version",
        "duration_ms",
        "result_count",
    }
    assert required.issubset(event.keys())
    assert event["collection_id"] == "obs_required_fields"
    assert event["model_version"] == engine.model_name
    assert event["adapter_version"] == "none"
    assert isinstance(event["duration_ms"], (int, float))
    assert event["result_count"] == 0

    parsed_logs = [json.loads(rec.getMessage()) for rec in caplog.records if rec.name == "vision_transfer.observability"]
    assert any(log["event_name"] == "collection_created" and log["collection_id"] == "obs_required_fields" for log in parsed_logs)


def test_ingestion_success_and_failure_emit_parseable_json_events(
    isolated_service: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger="vision_transfer.observability")
    image_path = isolated_service / "valid.png"
    Image.new("RGB", (32, 32), color="green").save(image_path)
    monkeypatch.setattr(engine, "get_embedding", lambda image: np.ones(512, dtype=np.float32))

    with TestClient(app) as client:
        assert client.post("/collections", json={"collection_id": "ingest_obs"}).status_code == 201

        res = client.post(
            "/collections/ingest_obs/items",
            json={
                "items": [
                    {"item_id": "good_1", "image_path": str(image_path)},
                    {"item_id": "bad_1", "image_path": str(isolated_service / "missing.png")},
                ]
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["ingested_count"] == 1
        assert len(body["failed_items"]) == 1

    events = [e for e in get_recent_events() if e.get("collection_id") == "ingest_obs"]
    ingested = [e for e in events if e["event_name"] == "items_ingested"]
    item_failed = [e for e in events if e["event_name"] == "ingestion_item_failed"]
    assert len(ingested) >= 1
    assert ingested[-1]["result_count"] == 1
    assert "duration_ms" in ingested[-1]
    assert "model_version" in ingested[-1]
    assert "adapter_version" in ingested[-1]

    assert len(item_failed) >= 1
    assert item_failed[-1]["error_type"]
    assert "duration_ms" in item_failed[-1]

    parsed_logs = [json.loads(rec.getMessage()) for rec in caplog.records if rec.name == "vision_transfer.observability"]
    assert any(log["event_name"] == "items_ingested" for log in parsed_logs)
    assert any(log["event_name"] == "ingestion_item_failed" for log in parsed_logs)

    metrics_text = render_prometheus_metrics()
    assert 'vision_transfer_ingestion_failures_total{collection_id="ingest_obs"' in metrics_text


def test_search_completion_emits_event_with_request_id_collection_id_and_modality(
    isolated_service: Path, monkeypatch: pytest.MonkeyPatch
):
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)
    monkeypatch.setattr(engine, "get_embedding", lambda image: vec)

    with TestClient(app) as client:
        assert client.post("/collections", json={"collection_id": "search_obs"}).status_code == 201
        coll = collection_manager.get_collection("search_obs")
        assert coll is not None
        coll.add_items(vectors=vec.reshape(1, -1), item_ids=["item_1"], metadatas=[{"color": "blue"}])

        text_res = client.post("/collections/search_obs/search", json={"query_text": "blue shoe", "top_k": 3})
        assert text_res.status_code == 200

        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color="blue").save(buf, format="PNG")
        img_res = client.post(
            "/collections/search_obs/search",
            files={"file": ("query.png", buf.getvalue(), "image/png")},
        )
        assert img_res.status_code == 200

    search_events = [
        e for e in get_recent_events() if e["event_name"] == "search_completed" and e.get("collection_id") == "search_obs"
    ]
    assert len(search_events) >= 2
    modalities = {e.get("query_modality") for e in search_events}
    assert modalities == {"text", "image"}

    for ev in search_events:
        assert ev["request_id"]
        assert ev["collection_id"] == "search_obs"
        assert ev["model_version"] == engine.model_name
        assert ev["adapter_version"] == "none"
        assert ev["result_count"] == 1
        assert isinstance(ev["duration_ms"], (int, float))

    metrics_text = render_prometheus_metrics()
    assert 'vision_transfer_faiss_latency_seconds_count{collection_id="search_obs",operation="search"}' in metrics_text
    assert 'vision_transfer_search_latency_seconds_count{collection_id="search_obs",modality="text"}' in metrics_text
    assert 'vision_transfer_search_latency_seconds_count{collection_id="search_obs",modality="image"}' in metrics_text
    assert 'vision_transfer_request_latency_seconds_count{interface="rest",operation="search"}' in metrics_text


def test_metrics_registry_exposes_expected_counter_histogram_and_gauge_names(isolated_service: Path):
    registry = get_metrics_registry()
    expected = {
        # counters
        "vision_transfer_requests_total": ("counter", {"interface", "operation", "status"}),
        "vision_transfer_failures_total": ("counter", {"operation", "error_type"}),
        "vision_transfer_ingestion_failures_total": ("counter", {"collection_id", "error_type"}),
        "vision_transfer_training_failures_total": ("counter", {"collection_id", "error_type"}),
        # histograms
        "vision_transfer_embedding_latency_seconds": ("histogram", {"modality", "model_version"}),
        "vision_transfer_faiss_latency_seconds": ("histogram", {"collection_id", "operation"}),
        "vision_transfer_request_latency_seconds": ("histogram", {"interface", "operation"}),
        "vision_transfer_training_duration_seconds": ("histogram", {"collection_id", "status"}),
        "vision_transfer_search_latency_seconds": ("histogram", {"collection_id", "modality"}),
        # gauges
        "vision_transfer_collection_items": ("gauge", {"collection_id"}),
        "vision_transfer_model_readiness": ("gauge", {"model_version"}),
        "vision_transfer_adapter_readiness": ("gauge", {"collection_id"}),
    }

    for name, (metric_type, required_labels) in expected.items():
        assert name in registry, f"Missing metric {name}"
        assert registry[name]["type"] == metric_type
        assert required_labels.issubset(set(registry[name]["label_names"]))

    with TestClient(app) as client:
        res = client.get("/metrics")
        assert res.status_code == 200
        text = res.text
        for name, (metric_type, _) in expected.items():
            assert f"# TYPE {name} {metric_type}" in text


def test_observability_redacts_raw_images_and_sensitive_metadata(isolated_service: Path):
    raw_img = Image.new("RGB", (8, 8), color="red")
    event = emit_event(
        "ingestion_item_failed",
        collection_id="secret_coll",
        error_type="validation_error",
        raw_image=b"\x89PNG\r\n\x1a\nraw-binary-payload",
        pil_image=raw_img,
        image_data_url="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
        metadata={
            "api_key": "sk-live-secret-999",
            "authorization": "Bearer top-secret-jwt",
            "nested": {"password": "hunter2", "safe_category": "footwear"},
        },
    )
    serialized = json.dumps(event)
    assert "raw-binary-payload" not in serialized
    assert "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB" not in serialized
    assert "sk-live-secret-999" not in serialized
    assert "top-secret-jwt" not in serialized
    assert "hunter2" not in serialized
    assert "footwear" in serialized
    assert "[REDACTED" in serialized


def test_training_failure_emits_error_type_and_duration_metrics(
    isolated_service: Path, monkeypatch: pytest.MonkeyPatch
):
    with TestClient(app) as client:
        assert client.post("/collections", json={"collection_id": "train_fail_coll"}).status_code == 201
        coll = collection_manager.get_collection("train_fail_coll")
        assert coll is not None
        vec = np.ones(512, dtype=np.float32)
        coll.add_items(vectors=vec.reshape(1, -1), item_ids=["item_1"])

        monkeypatch.setattr(
            engine,
            "get_text_embedding",
            lambda text: (_ for _ in ()).throw(RuntimeError("simulated encoder crash")),
        )

        res = client.post(
            "/collections/train_fail_coll/active-learning/fine-tune",
            json={"training_pairs": [{"item_id": "item_1", "text": "sneakers"}]},
        )
        assert res.status_code == 202

    failed_events = [
        e
        for e in get_recent_events()
        if e["event_name"] == "adapter_training_failed" and e.get("collection_id") == "train_fail_coll"
    ]
    assert len(failed_events) >= 1
    ev = failed_events[-1]
    assert ev["error_type"] == "RuntimeError"
    assert isinstance(ev["duration_ms"], (int, float))
    assert ev["duration_ms"] >= 0

    metrics_text = render_prometheus_metrics()
    assert 'vision_transfer_training_failures_total{collection_id="train_fail_coll",error_type="RuntimeError"}' in metrics_text
    assert 'vision_transfer_training_duration_seconds_count{collection_id="train_fail_coll",status="error"}' in metrics_text


def test_model_readiness_gauge_changes_on_load_and_failure(
    isolated_service: Path, monkeypatch: pytest.MonkeyPatch
):
    import core.engine as engine_module

    test_engine = InferenceEngine()
    metrics_initial = render_prometheus_metrics()
    assert f'vision_transfer_model_readiness{{model_version="{test_engine.model_name}"}} 0' in metrics_initial

    class DummyParam:
        requires_grad = True

    class DummyModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return [DummyParam()]

    monkeypatch.setattr(engine_module.CLIPProcessor, "from_pretrained", classmethod(lambda cls, name: object()))
    monkeypatch.setattr(engine_module.CLIPModel, "from_pretrained", classmethod(lambda cls, name: DummyModel()))

    test_engine.initialize()
    metrics_ready = render_prometheus_metrics()
    assert f'vision_transfer_model_readiness{{model_version="{test_engine.model_name}"}} 1' in metrics_ready

    def fail_load(cls, name):
        raise RuntimeError("weights unavailable")

    monkeypatch.setattr(engine_module.CLIPModel, "from_pretrained", classmethod(fail_load))
    with pytest.raises(RuntimeError, match="weights unavailable"):
        test_engine.initialize()

    metrics_failed = render_prometheus_metrics()
    assert f'vision_transfer_model_readiness{{model_version="{test_engine.model_name}"}} 0' in metrics_failed
    assert any(
        e["event_name"] == "model_load_failed" and e.get("error_type") == "RuntimeError"
        for e in get_recent_events()
    )


def test_persistence_snapshot_and_rehydration_emit_events_and_metrics(
    isolated_service: Path, monkeypatch: pytest.MonkeyPatch
):
    coll = collection_manager.create_collection("persist_obs")
    vec = np.ones(512, dtype=np.float32)
    coll.add_items(vectors=vec.reshape(1, -1), item_ids=["sku_1"])

    events = [e for e in get_recent_events() if e.get("collection_id") == "persist_obs"]
    snapshots = [e for e in events if e["event_name"] == "snapshot_written"]
    assert len(snapshots) >= 2
    assert snapshots[-1]["result_count"] == 1
    assert isinstance(snapshots[-1]["duration_ms"], (int, float))

    metrics_text = render_prometheus_metrics()
    assert 'vision_transfer_collection_items{collection_id="persist_obs"} 1' in metrics_text
    assert 'vision_transfer_faiss_latency_seconds_count{collection_id="persist_obs",operation="snapshot"}' in metrics_text
    assert 'vision_transfer_faiss_latency_seconds_count{collection_id="persist_obs",operation="add"}' in metrics_text

    # Rehydrate into fresh map
    monkeypatch.setattr(collection_manager, "_collections", {})
    count = collection_manager.rehydrate_all()
    assert count == 1
    assert any(e["event_name"] == "collections_rehydrated" and e["result_count"] == 1 for e in get_recent_events())

    # Snapshot write failure emits snapshot_write_failed
    import core.collection_manager as cm_module

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cm_module.faiss, "write_index", fail_write)
    with pytest.raises(OSError, match="disk full"):
        coll.save_snapshot()
    assert any(
        e["event_name"] == "snapshot_write_failed"
        and e.get("collection_id") == "persist_obs"
        and e.get("error_type") == "OSError"
        for e in get_recent_events()
    )


def test_training_success_and_adapter_readiness_seam(
    isolated_service: Path, monkeypatch: pytest.MonkeyPatch
):
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)

    with TestClient(app) as client:
        assert client.post("/collections", json={"collection_id": "train_ok_coll"}).status_code == 201
        coll = collection_manager.get_collection("train_ok_coll")
        assert coll is not None
        coll.add_items(vectors=vec.reshape(1, -1), item_ids=["item_1"])

        assert 'vision_transfer_adapter_readiness{collection_id="train_ok_coll"} 0' in render_prometheus_metrics()

        sample_res = client.post(
            "/collections/train_ok_coll/active-learning/sample",
            json={"sample_size": 1, "k_clusters": 1},
        )
        assert sample_res.status_code == 200

        tune_res = client.post(
            "/collections/train_ok_coll/active-learning/fine-tune",
            json={"training_pairs": [{"item_id": "item_1", "text": "sneaker"}], "epochs": 2},
        )
        assert tune_res.status_code == 202

    events = [e for e in get_recent_events() if e.get("collection_id") == "train_ok_coll"]
    assert any(e["event_name"] == "active_learning_sampled" and e["result_count"] == 1 for e in events)
    assert any(e["event_name"] == "adapter_training_started" for e in events)
    completed = [e for e in events if e["event_name"] == "adapter_training_completed"]
    assert len(completed) >= 1
    assert completed[-1]["result_count"] == 1
    assert completed[-1]["adapter_version"] != "none"

    metrics_text = render_prometheus_metrics()
    assert 'vision_transfer_adapter_readiness{collection_id="train_ok_coll"} 1' in metrics_text
    assert 'vision_transfer_training_duration_seconds_count{collection_id="train_ok_coll",status="success"}' in metrics_text


@pytest.mark.anyio
async def test_mcp_interface_emits_structured_events_and_metrics(
    isolated_service: Path, monkeypatch: pytest.MonkeyPatch
):
    from mcp_server import server

    img_path = isolated_service / "mcp_item.png"
    Image.new("RGB", (16, 16), color="red").save(img_path)

    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda image: vec)
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)

    collection_manager.create_collection("mcp_obs")
    ingest_res = await server.call_tool(
        "ingest_items",
        {"collection_id": "mcp_obs", "items": [{"item_id": "mcp_1", "image_path": str(img_path)}]},
    )
    assert not ingest_res.is_error

    text_res = await server.call_tool(
        "semantic_text_search",
        {"collection_id": "mcp_obs", "query_text": "red shirt", "top_k": 1},
    )
    assert not text_res.is_error

    events = [e for e in get_recent_events() if e.get("collection_id") == "mcp_obs"]
    assert any(e["event_name"] == "items_ingested" and e["result_count"] == 1 for e in events)
    assert any(
        e["event_name"] == "search_completed" and e.get("query_modality") == "text" and e["result_count"] == 1
        for e in events
    )

    metrics_text = render_prometheus_metrics()
    assert 'vision_transfer_request_latency_seconds_count{interface="mcp",operation="ingest_items"}' in metrics_text
    assert 'vision_transfer_request_latency_seconds_count{interface="mcp",operation="semantic_text_search"}' in metrics_text


def test_health_endpoint_exposes_readiness_signal(isolated_service: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "ready", True)
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["model_ready"] is True
        assert data["model_version"] == engine.model_name
        assert "collections_count" in data
        assert "items_indexed" in data

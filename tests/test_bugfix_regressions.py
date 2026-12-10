import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from core.collection_manager import CollectionManager, matches_filter
from core.engine import InferenceEngine, ModelNotReadyError, engine
from core.observability import emit_event, reset_observability
from main import app
from mcp_server import server
from service.benchmark import main as benchmark_main
from service.domain_adapter import DomainAdapter, run_collection_fine_tuning
from service.evaluator import evaluate_benchmark
from service.quality_gate import build_quality_gate_artifact, main as quality_gate_main


def test_delete_collection_rejects_path_traversal(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    manager.create_collection("keep_me")

    with pytest.raises(ValueError, match="Invalid collection_id"):
        manager.delete_collection("..")

    assert (tmp_path / "collections" / "keep_me").exists()
    assert manager.get_collection("keep_me") is not None


def test_matches_filter_rejects_string_target_for_in_operator():
    assert matches_filter({"category": "foot"}, {"category": {"$in": "footwear"}}) is False
    assert matches_filter({"category": "footwear"}, {"category": {"$in": ["footwear", "bags"]}}) is True


def test_add_items_rolls_back_sqlite_and_faiss_when_snapshot_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import core.collection_manager as cm_module

    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    coll = manager.create_collection("atomic_coll")

    v1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    coll.add_items(vectors=v1, item_ids=["item_1"])
    assert coll.total_items == 1

    original_write = cm_module.faiss.write_index

    def failing_write(*args, **kwargs):
        raise OSError("simulated disk error")

    monkeypatch.setattr(cm_module.faiss, "write_index", failing_write)
    v2 = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(OSError, match="simulated disk error"):
        coll.add_items(vectors=v2, item_ids=["item_2"])

    assert coll.total_items == 1
    assert coll.get_item_vector("item_2") is None

    # Restoring disk write allows adding item_2 cleanly with no vector_id collision
    monkeypatch.setattr(cm_module.faiss, "write_index", original_write)
    assert coll.add_items(vectors=v2, item_ids=["item_2"]) == 1
    assert coll.total_items == 2


def test_search_non_positive_top_k_and_rehydrate_corrupt_isolation(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    good = manager.create_collection("good_coll")
    good.add_items(vectors=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), item_ids=["ok_1"])
    assert good.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=0) == []
    assert good.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=-2) == []

    bad_dir = tmp_path / "collections" / "corrupt_coll"
    bad_dir.mkdir(parents=True)
    (bad_dir / "index.faiss").write_bytes(b"not-a-faiss-index")

    reloaded = CollectionManager(storage_dir=tmp_path, dimension=4)
    count = reloaded.rehydrate_all()
    assert count == 1
    assert reloaded.get_collection("good_coll") is not None
    assert reloaded.get_collection("corrupt_coll") is None


def test_uninitialized_engine_raises_model_not_ready_and_api_returns_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    uninit_engine = InferenceEngine()
    with pytest.raises(ModelNotReadyError):
        uninit_engine.get_text_embedding("hello")

    from core.collection_manager import collection_manager

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "model", None)
    monkeypatch.setattr(engine, "processor", None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    with TestClient(app) as client:
        assert client.post("/collections", json={"collection_id": "ready_check"}).status_code == 201
        coll = collection_manager.get_collection("ready_check")
        assert coll is not None
        coll.add_items(vectors=np.ones((1, 512), dtype=np.float32), item_ids=["item_1"])

        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color="blue").save(buf, format="PNG")
        res = client.post(
            "/collections/ready_check/search",
            files={"file": ("query.png", buf.getvalue(), "image/png")},
        )
        assert res.status_code == 503


def test_search_and_ingestion_input_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from core.collection_manager import collection_manager

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    img_path = tmp_path / "item.png"
    Image.new("RGB", (16, 16), color="red").save(img_path)
    monkeypatch.setattr(engine, "get_embedding", lambda im: np.ones(512, dtype=np.float32))

    with TestClient(app) as client:
        assert client.post("/collections", json={"collection_id": "val_coll"}).status_code == 201

        # Duplicate item_id in batch fails per-item without aborting the first item
        ingest_res = client.post(
            "/collections/val_coll/items",
            json={
                "items": [
                    {"item_id": "dup_1", "image_path": str(img_path)},
                    {"item_id": "dup_1", "image_path": str(img_path)},
                ]
            },
        )
        assert ingest_res.status_code == 200
        ingest_data = ingest_res.json()
        assert ingest_data["ingested_count"] == 1
        assert len(ingest_data["failed_items"]) == 1
        assert ingest_data["failed_items"][0]["item_id"] == "dup_1"

        # Malformed multipart filter must fail closed (400), not silently return unfiltered results
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color="red").save(buf, format="PNG")
        bad_filter = client.post(
            "/collections/val_coll/search",
            files={"file": ("query.png", buf.getvalue(), "image/png")},
            data={"filter": "{bad-json"},
        )
        assert bad_filter.status_code == 400

        # top_k < 1 and whitespace-only query_text must return 400
        bad_k = client.post("/collections/val_coll/search", json={"query_text": "shoe", "top_k": 0})
        assert bad_k.status_code == 400

        bad_text = client.post("/collections/val_coll/search", json={"query_text": "   "})
        assert bad_text.status_code == 400


@pytest.mark.anyio
async def test_mcp_ingest_handles_duplicate_existing_item_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from core.collection_manager import collection_manager

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    coll = collection_manager.create_collection("mcp_dup_coll")
    coll.add_items(vectors=np.ones((1, 512), dtype=np.float32), item_ids=["existing_1"])

    img_path = tmp_path / "img.png"
    Image.new("RGB", (16, 16), color="blue").save(img_path)
    monkeypatch.setattr(engine, "get_embedding", lambda im: np.ones(512, dtype=np.float32))

    res = await server.call_tool(
        "ingest_items",
        {
            "collection_id": "mcp_dup_coll",
            "items": [{"item_id": "existing_1", "image_path": str(img_path)}],
        },
    )
    assert not res.is_error
    payload = json.loads(res.content[0].text)
    assert payload["status"] == "error"
    assert "persist" in payload["error"].lower()


def test_observability_redacts_embedded_secrets_in_strings(caplog: pytest.LogCaptureFixture):
    import logging

    reset_observability()
    caplog.set_level(logging.ERROR, logger="vision_transfer.observability")
    msg = "Failed request with Bearer supersecret.jwt.token and data:image/png;base64,AAAA1234=="
    event = emit_event("search_failed", error_type="fetch_error", error=msg)
    assert "supersecret.jwt.token" not in event["error"]
    assert "AAAA1234==" not in event["error"]
    assert "[REDACTED]" in event["error"]
    parsed_logs = [json.loads(rec.getMessage()) for rec in caplog.records if rec.name == "vision_transfer.observability"]
    assert len(parsed_logs) == 1
    assert "supersecret.jwt.token" not in parsed_logs[0]["error"]
    assert "AAAA1234==" not in parsed_logs[0]["error"]


def test_quality_gate_enforces_protected_thresholds_and_preserves_adapter_version(tmp_path: Path):
    expected = {
        "dataset_version": "bench-v1",
        "metrics": {"recall_at_1_by_modality": {"text": 0.80, "image": 1.0}},
        "protected_thresholds": {"text_recall_at_1": 0.90, "text_mrr": 0.85},
        "tolerances": {"text_recall_at_1": 0.0, "text_mrr": 0.0},
    }
    evaluation = {
        "dataset_version": "bench-v1",
        "model_version": "clip-v1",
        "adapter": {"path": "adapters/demo.pt"},
        "metrics": {
            "recall_at_1_by_modality": {"text": 0.85, "image": 1.0},
            "metrics_by_modality": {"text": {"mrr": 0.90}},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }

    artifact = build_quality_gate_artifact(evaluation=evaluation, expected=expected)
    assert artifact["gate"]["passed"] is False
    assert {v["metric"] for v in artifact["gate"]["violations"]} == {"text_recall_at_1"}
    assert artifact["thresholds"]["text_mrr"] == 0.85

    passing_eval = {
        "dataset_version": "bench-v1",
        "model_version": "clip-v1",
        "adapter": {"path": "adapters/demo.pt"},
        "metrics": {
            "recall_at_1_by_modality": {"text": 1.0, "image": 1.0},
            "filter_correctness": 1.0,
            "test_pass_rate": 1.0,
        },
    }
    eval_path = tmp_path / "eval.json"
    out_path = tmp_path / "gate.json"
    eval_path.write_text(json.dumps(passing_eval), encoding="utf-8")
    exit_code = quality_gate_main(
        ["--evaluation", str(eval_path), "--output", str(out_path), "--git-commit", "abc"]
    )
    assert exit_code == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["identifiers"]["adapter_version"] == "adapters/demo.pt"


def test_restricted_benchmark_auto_redacts_without_explicit_ci_safe_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from core.collection_manager import collection_manager

    secret_img = tmp_path / "secret_prototype_img.png"
    Image.new("RGB", (32, 32), color="blue").save(secret_img)
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "model", object())
    monkeypatch.setattr(engine, "get_embedding", lambda im: vec)
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: vec)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path / "mgr")
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "mgr" / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})

    bench = {
        "schema_version": "benchmark-v1",
        "dataset_version": "priv-v1",
        "collection_id": "priv_coll",
        "owner": "secret-owner",
        "access": {"classification": "restricted", "ci_safe": False},
        "annotation": {"provenance": "expert", "annotator_count": 2, "disagreement_rate": 0.0},
        "items": [
            {
                "item_id": "priv_item_1",
                "group_id": "priv_grp_1",
                "split": "test",
                "captured_at": "2026-02-01",
                "image_path": str(secret_img),
            }
        ],
        "queries": [
            {
                "query_id": "priv_q_1",
                "split": "test",
                "modality": "text",
                "query": "secret query string",
                "relevant_items": ["priv_item_1"],
                "relevant_groups": ["priv_grp_1"],
            }
        ],
    }
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    # evaluate_benchmark directly on restricted dataset without ci_safe_mode=True
    coll = collection_manager.create_collection("priv_coll")
    coll.add_items(vectors=vec.reshape(1, -1), item_ids=["priv_item_1"], group_ids=["priv_grp_1"])
    direct_eval = evaluate_benchmark(bench_path, split="test")
    assert direct_eval["redacted"] is True
    assert "queries" not in direct_eval

    # benchmark CLI without --ci-safe still auto-redacts restricted benchmarks
    out_path = tmp_path / "bench-out.json"
    assert (
        benchmark_main(
            [
                "--benchmark",
                str(bench_path),
                "--storage-dir",
                str(tmp_path / "bench_storage"),
                "--output",
                str(out_path),
            ]
        )
        == 0
    )
    out_text = out_path.read_text(encoding="utf-8")
    assert "secret query string" not in out_text
    assert "secret_prototype_img.png" not in out_text


def test_fine_tuning_clones_existing_adapter_instead_of_mutating_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from core.collection_manager import collection_manager

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    monkeypatch.setattr(engine, "device", "cpu")

    coll = collection_manager.create_collection("clone_coll")
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    coll.add_items(vectors=v.reshape(1, -1), item_ids=["item_1"])
    initial_adapter = DomainAdapter(dimension=512)
    coll.save_adapter(initial_adapter)

    target = np.zeros(512, dtype=np.float32)
    target[1] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: target)

    run_collection_fine_tuning(
        collection_id="clone_coll",
        training_pairs=[{"item_id": "item_1", "text": "move"}],
        epochs=2,
        lr=0.05,
    )

    assert coll.adapter is not None
    assert coll.adapter is not initial_adapter

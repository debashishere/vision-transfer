import json
from pathlib import Path

import numpy as np
import pytest

from core.collection_manager import collection_manager
from core.engine import engine
from service.benchmark import (
    BenchmarkValidationError,
    append_benchmark_history,
    build_benchmark_run_record,
    compare_benchmark_history,
    compute_labels_digest,
    inspect_benchmark_metadata,
    load_benchmark,
    main as benchmark_main,
    sanitize_evaluation_for_ci,
)
from service.evaluator import evaluate_benchmark, evaluate_manifest, run_benchmark_evaluation


def _benchmark_payload():
    return {
        "schema_version": "benchmark-v1",
        "dataset_version": "catalog-2026-01",
        "owner": "search-quality",
        "access": {"classification": "restricted", "ci_safe": False},
        "annotation": {
            "provenance": "annotated by catalog reviewers",
            "annotator_count": 2,
            "disagreement_rate": 0.1,
        },
        "items": [
            {"item_id": "shoe-a", "group_id": "product-a", "split": "test", "captured_at": "2026-01-02"},
            {"item_id": "shoe-b", "group_id": "product-b", "split": "test", "captured_at": "2026-01-03"},
        ],
        "queries": [
            {
                "query_id": "q-a",
                "split": "test",
                "modality": "text",
                "query": "blue shoe",
                "relevant_items": ["shoe-a"],
                "relevant_groups": ["product-a"],
                "hard_negative_items": ["shoe-b"],
                "graded_relevance": {"shoe-a": 3, "shoe-b": 0},
                "filter": {"category": "footwear"},
            }
        ],
    }


def _install_representative_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic multi-concept embedding stub matching color + product shape."""
    concepts = [
        ("blue", 0),
        ("cobalt", 0),
        ("navy", 0),
        ("red", 1),
        ("crimson", 1),
        ("green", 2),
        ("emerald", 2),
        ("yellow", 3),
        ("gold", 3),
        ("teal", 4),
        ("orange", 5),
        ("amber", 5),
        ("purple", 6),
        ("violet", 6),
        ("shoe", 7),
        ("sneaker", 7),
        ("runner", 7),
        ("loafer", 7),
        ("boot", 8),
        ("tote", 9),
        ("handbag", 9),
        ("satchel", 10),
        ("backpack", 11),
        ("pack", 11),
        ("mug", 12),
        ("lamp", 13),
    ]

    def _encode_tokens(text: str) -> np.ndarray:
        vec = np.zeros(512, dtype=np.float32)
        lowered = text.lower()
        for token, idx in concepts:
            if token in lowered:
                vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def fake_text_embedding(text: str) -> np.ndarray:
        return _encode_tokens(text)

    def fake_image_embedding(image) -> np.ndarray:
        arr = np.asarray(image)
        # Identify dominant product color from non-background pixels
        bg_dist = np.abs(arr.astype(np.int16) - np.array([240, 240, 245])).sum(axis=-1)
        fg_pixels = arr[bg_dist > 55]
        color_token = "blue"
        if len(fg_pixels):
            bright = fg_pixels[fg_pixels.max(axis=-1) > 85]
            mean_rgb = (bright if len(bright) else fg_pixels).mean(axis=0)
            r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
            if r > 180 and g > 150 and b < 80:
                color_token = "yellow"
            elif r > 180 and g > 80 and b < 80:
                color_token = "orange"
            elif r > 170 and b < 90 and g < 90:
                color_token = "red"
            elif b > 150 and r > 100 and g < 90:
                color_token = "purple"
            elif g > 120 and b > 120 and r < 80:
                color_token = "teal"
            elif b > r and b > g:
                color_token = "blue"
            elif g >= r and g >= b:
                color_token = "green"

        if arr.shape[0] < 128 or arr.shape[1] < 128:
            return _encode_tokens(f"{color_token} shoe")

        # Identify product shape from silhouette cues
        shape_token = "mug"
        clasp_patch = arr[64:86, 56:78]
        has_clasp = bool(((clasp_patch[:, :, 0] > 210) & (clasp_patch[:, :, 1] > 200) & (clasp_patch[:, :, 2] < 170)).any())
        if has_clasp:
            shape_token = "satchel"
        elif arr[96:109, 44:86].mean() < 110 and arr[70:90, 35:55].mean() > 210:
            shape_token = "lamp"
        elif arr[90:103, 25:105].min() < 60 and arr[16:32, 48:80].min() > 180:
            shape_token = "shoe"
        elif arr[16:32, 48:80].min() < 80:
            if arr[70:94, 42:86].min() < 55:
                shape_token = "backpack"
            else:
                shape_token = "tote"

        return _encode_tokens(f"{color_token} {shape_token}")

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "get_text_embedding", fake_text_embedding)
    monkeypatch.setattr(engine, "get_embedding", fake_image_embedding)


def test_load_benchmark_returns_stable_selected_split_without_private_paths(tmp_path: Path):
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(_benchmark_payload()), encoding="utf-8")

    manifest = load_benchmark(path, split="test")

    assert manifest["dataset_version"] == "catalog-2026-01"
    assert manifest["queries"][0]["query_id"] == "q-a"
    assert manifest["items"] == sorted(manifest["items"], key=lambda item: item["item_id"])
    assert manifest["labels_digest"].startswith("sha256:")
    assert "access" not in manifest
    assert "owner" not in manifest


def test_load_benchmark_rejects_group_leakage_between_splits(tmp_path: Path):
    payload = _benchmark_payload()
    payload["items"].append(
        {"item_id": "shoe-a-variant", "group_id": "product-a", "split": "train", "captured_at": "2026-01-01"}
    )
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="group.*split"):
        load_benchmark(path)


def test_benchmark_validates_access_controls_time_splits_and_annotation_provenance(tmp_path: Path):
    # Restricted dataset cannot be marked ci_safe=True
    restricted_bad = _benchmark_payload()
    restricted_bad["access"] = {"classification": "restricted", "ci_safe": True}
    bad_path = tmp_path / "bad_access.json"
    bad_path.write_text(json.dumps(restricted_bad), encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="ci_safe=false"):
        load_benchmark(bad_path)

    # Test item cannot precede train item in time
    bad_time = _benchmark_payload()
    bad_time["items"].append(
        {"item_id": "train-shoe", "group_id": "product-train", "split": "train", "captured_at": "2026-02-01"}
    )
    time_path = tmp_path / "bad_time.json"
    time_path.write_text(json.dumps(bad_time), encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="precede train"):
        load_benchmark(time_path)

    # Disagreement rate must be within [0, 1] and annotator_count >= 1
    bad_annotation = _benchmark_payload()
    bad_annotation["annotation"]["disagreement_rate"] = 1.5
    ann_path = tmp_path / "bad_ann.json"
    ann_path.write_text(json.dumps(bad_annotation), encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="disagreement_rate"):
        load_benchmark(ann_path)

    # Hard negative cannot have positive graded relevance
    bad_hn = _benchmark_payload()
    bad_hn["queries"][0]["graded_relevance"]["shoe-b"] = 2
    hn_path = tmp_path / "bad_hn.json"
    hn_path.write_text(json.dumps(bad_hn), encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="hard_negative_items"):
        load_benchmark(hn_path)


def test_checked_in_representative_benchmark_meets_schema_split_and_asset_contract():
    benchmark_path = Path("benchmarks/representative-v1/benchmark.json")
    assert benchmark_path.exists()

    meta = inspect_benchmark_metadata(benchmark_path)
    assert meta["schema_version"] == "benchmark-v1"
    assert meta["dataset_version"] == "representative-catalog-2026-01"
    assert meta["access_classification"] == "public"
    assert meta["ci_safe"] is True
    assert meta["annotation"]["annotator_count"] == 3
    assert meta["annotation"]["disagreement_rate"] == 0.1
    assert meta["annotation"]["adjudicated_query_count"] >= 3
    assert meta["splits"]["train"]["items"] == 8
    assert meta["splits"]["test"]["items"] == 16
    assert meta["splits"]["test"]["queries"] == 16
    assert "owner" not in meta

    train_split = load_benchmark(benchmark_path, split="train")
    test_split = load_benchmark(benchmark_path, split="test")

    train_groups = {item["group_id"] for item in train_split["items"]}
    test_groups = {item["group_id"] for item in test_split["items"]}
    assert len(train_groups) == 4
    assert len(test_groups) == 8
    assert train_groups.isdisjoint(test_groups)
    assert max(item["captured_at"] for item in train_split["items"]) < min(
        item["captured_at"] for item in test_split["items"]
    )

    modalities = {q["modality"] for q in test_split["queries"]}
    assert modalities == {"image", "text"}
    assert any(q.get("hard_negative_items") for q in test_split["queries"])
    assert any(q.get("graded_relevance") for q in test_split["queries"])
    assert any(q.get("filter") for q in test_split["queries"])
    assert any(q.get("expected_outcome", {}).get("empty") is True for q in test_split["queries"])

    for entry in train_split["items"] + test_split["items"] + test_split["queries"]:
        if entry.get("image_path"):
            assert Path(entry["image_path"]).exists(), f"Missing benchmark image: {entry['image_path']}"


def test_representative_benchmark_runs_deterministically_and_reports_hard_negatives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_representative_embeddings(monkeypatch)
    benchmark_path = Path("benchmarks/representative-v1/benchmark.json")

    first = run_benchmark_evaluation(
        benchmark_path=benchmark_path,
        storage_dir=tmp_path / "run1",
        model_version="clip-test-v1",
        git_commit="abc1234",
        ci_safe_mode=False,
    )
    second = run_benchmark_evaluation(
        benchmark_path=benchmark_path,
        storage_dir=tmp_path / "run2",
        model_version="clip-test-v1",
        git_commit="abc1234",
        ci_safe_mode=False,
    )

    assert first == second
    assert first["dataset_version"] == "representative-catalog-2026-01"
    assert first["query_count"] == 16
    assert first["labels_digest"].startswith("sha256:")
    assert "owner" not in first
    assert "access" not in first

    metrics = first["metrics"]
    assert metrics["recall_at_1"] == pytest.approx(0.5625)
    # 3 queries set group_by=True with 2 variants in the target group (so 1 variant returned per group)
    assert metrics["recall_at_5"] == pytest.approx(0.90625)
    assert metrics["mrr"] == 1.0
    assert metrics["group_recall_at_1"] == 1.0
    assert 0.85 <= metrics["ndcg_at_5"] <= 1.0
    assert 0.85 <= metrics["ndcg_at_10"] <= 1.0
    assert metrics["hard_negative_pass_rate"] == 1.0
    assert metrics["filter_correctness"] == 1.0
    assert metrics["outcome_correctness"] == 1.0
    assert metrics["test_pass_rate"] == 1.0
    assert metrics["metrics_by_modality"]["image"]["group_recall_at_1"] == 1.0
    assert metrics["metrics_by_modality"]["text"]["group_recall_at_1"] == 1.0
    assert metrics["metrics_by_modality"]["image"]["recall_at_5"] >= 0.9
    assert metrics["metrics_by_modality"]["text"]["recall_at_5"] >= 0.85


def test_evaluator_detects_hard_negative_ranking_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    coll = collection_manager.create_collection("hn_test_catalog")
    v_rel = np.zeros(512, dtype=np.float32)
    v_rel[0] = 1.0
    v_hn = np.zeros(512, dtype=np.float32)
    v_hn[1] = 1.0
    coll.add_items(
        vectors=np.stack([v_rel, v_hn]),
        item_ids=["relevant_shoe", "hard_neg_bag"],
        group_ids=["grp_rel", "grp_hn"],
    )
    # Query points directly at the hard negative
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: v_hn)

    result = evaluate_manifest(
        manifest={
            "dataset_version": "hn-test-v1",
            "collection_id": "hn_test_catalog",
            "queries": [
                {
                    "query_id": "q_hn",
                    "modality": "text",
                    "query": "blue shoe",
                    "relevant_items": ["relevant_shoe"],
                    "relevant_groups": ["grp_rel"],
                    "hard_negative_items": ["hard_neg_bag"],
                }
            ],
        },
        collection_id="hn_test_catalog",
    )

    assert result["queries"][0]["hard_negative_hits"] == 1
    assert result["queries"][0]["hard_negative_passed"] is False
    assert result["metrics"]["hard_negative_pass_rate"] == 0.0
    assert result["metrics"]["test_pass_rate"] == 0.0


def test_private_benchmark_redacts_sensitive_data_in_ci_logs_artifacts_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    _install_representative_embeddings(monkeypatch)
    from PIL import Image

    secret_dir = tmp_path / "private_bucket"
    secret_dir.mkdir()
    secret_img = secret_dir / "confidential_prototype_sku.png"
    Image.new("RGB", (64, 64), (30, 80, 200)).save(secret_img)

    private_payload = {
        "schema_version": "benchmark-v1",
        "dataset_version": "private-catalog-2026-02",
        "collection_id": "private_eval",
        "owner": "internal-merchandising-secret-owner",
        "access": {"classification": "restricted", "ci_safe": False},
        "annotation": {
            "provenance": "internal expert panel",
            "annotator_count": 2,
            "disagreement_rate": 0.05,
        },
        "items": [
            {
                "item_id": "secret_sku_001",
                "group_id": "secret_grp_001",
                "split": "test",
                "captured_at": "2026-02-10",
                "image_path": str(secret_img),
                "metadata": {"category": "footwear", "secret_vendor": "AcmeHidden"},
            }
        ],
        "queries": [
            {
                "query_id": "secret_q_001",
                "split": "test",
                "modality": "text",
                "query": "confidential prototype cobalt sneaker",
                "relevant_items": ["secret_sku_001"],
                "relevant_groups": ["secret_grp_001"],
                "filter": {"category": "footwear"},
            }
        ],
    }
    bench_path = tmp_path / "private-benchmark.json"
    bench_path.write_text(json.dumps(private_payload), encoding="utf-8")

    artifact_path = tmp_path / "artifacts" / "private-run.json"
    exit_code = benchmark_main(
        [
            "--benchmark",
            str(bench_path),
            "--split",
            "test",
            "--ci-safe",
            "--storage-dir",
            str(tmp_path / "storage"),
            "--model-version",
            "clip-v1",
            "--git-commit",
            "deadbeef",
            "--output",
            str(artifact_path),
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    stdout_logs = captured.out
    stderr_logs = captured.err
    artifact_text = artifact_path.read_text(encoding="utf-8")
    for sensitive in (
        "internal-merchandising-secret-owner",
        "confidential_prototype_sku.png",
        "confidential prototype cobalt sneaker",
        "secret_sku_001",
        "secret_q_001",
        "AcmeHidden",
    ):
        assert sensitive not in stdout_logs
        assert sensitive not in stderr_logs
        assert sensitive not in artifact_text

    artifact = json.loads(artifact_text)
    assert artifact["evaluation"]["redacted"] is True
    assert artifact["evaluation"]["ci_safe"] is False
    assert "queries" not in artifact["evaluation"]
    assert artifact["run_record"]["metrics"]["recall_at_1"] == 1.0

    # Also verify missing private asset error messages redact the private path
    secret_img.unlink()
    with pytest.raises(FileNotFoundError) as exc_info:
        run_benchmark_evaluation(
            benchmark_path=bench_path,
            storage_dir=tmp_path / "storage_err",
            ci_safe_mode=True,
        )
    assert "confidential_prototype_sku.png" not in str(exc_info.value)


def test_benchmark_history_tracks_versions_over_time_and_rejects_label_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_representative_embeddings(monkeypatch)
    benchmark_path = Path("benchmarks/representative-v1/benchmark.json")
    history_path = tmp_path / "artifacts" / "benchmark-history.jsonl"

    # Run 1: base model v1
    assert (
        benchmark_main(
            [
                "--benchmark",
                str(benchmark_path),
                "--split",
                "test",
                "--ci-safe",
                "--storage-dir",
                str(tmp_path / "storage1"),
                "--model-version",
                "clip-vit-b32-v1",
                "--adapter-version",
                "none",
                "--git-commit",
                "commit-001",
                "--history-file",
                str(history_path),
            ]
        )
        == 0
    )

    # Run 2: new model/adapter version on the exact same benchmark test labels
    comparison_output = tmp_path / "artifacts" / "comparison.json"
    assert (
        benchmark_main(
            [
                "--benchmark",
                str(benchmark_path),
                "--split",
                "test",
                "--ci-safe",
                "--storage-dir",
                str(tmp_path / "storage2"),
                "--model-version",
                "clip-vit-b32-v2",
                "--adapter-version",
                "adapter-2026-02",
                "--git-commit",
                "commit-002",
                "--history-file",
                str(history_path),
                "--output",
                str(comparison_output),
            ]
        )
        == 0
    )

    payload = json.loads(comparison_output.read_text(encoding="utf-8"))
    comparison = payload["comparison"]
    assert comparison["run_count"] == 2
    assert comparison["labels_unchanged"] is True
    assert comparison["baseline"]["model_version"] == "clip-vit-b32-v1"
    assert comparison["baseline"]["adapter_version"] == "none"
    assert comparison["current"]["model_version"] == "clip-vit-b32-v2"
    assert comparison["current"]["adapter_version"] == "adapter-2026-02"
    assert comparison["deltas"]["recall_at_1"]["delta"] == 0.0
    assert comparison["deltas"]["group_recall_at_1"]["delta"] == 0.0
    assert comparison["run_count"] == 2
    assert len(comparison["timeline"]) == 2

    # Attempting to record a run with mutated test labels for the same dataset_version & split must fail
    drifted_record = dict(payload["run_record"])
    drifted_record["labels_digest"] = "sha256:0000000000000000"
    with pytest.raises(BenchmarkValidationError, match="labels_digest changed"):
        append_benchmark_history(history_path, drifted_record)


    # Standalone --compare-history mode compares recorded runs without re-running inference
    standalone_output = tmp_path / "artifacts" / "standalone-comparison.json"
    assert (
        benchmark_main(
            [
                "--compare-history",
                str(history_path),
                "--output",
                str(standalone_output),
            ]
        )
        == 0
    )
    standalone_payload = json.loads(standalone_output.read_text(encoding="utf-8"))
    assert standalone_payload["run_count"] == 2
    assert standalone_payload["labels_unchanged"] is True


def test_evaluator_cli_supports_benchmark_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from service import evaluator

    _install_representative_embeddings(monkeypatch)
    output_path = tmp_path / "artifacts" / "bench-eval.json"
    exit_code = evaluator.main(
        [
            "--benchmark",
            "benchmarks/representative-v1/benchmark.json",
            "--split",
            "test",
            "--ci-safe",
            "--storage-dir",
            str(tmp_path / "storage"),
            "--model-version",
            "clip-cli-bench",
            "--git-commit",
            "beef123",
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["dataset_version"] == "representative-catalog-2026-01"
    assert payload["model_version"] == "clip-cli-bench"
    assert payload["benchmark"]["split"] == "test"
    assert payload["metrics"]["group_recall_at_1"] == 1.0


def test_scheduled_benchmark_workflow_is_configured():
    schedule_text = Path(".github/workflows/benchmark-schedule.yml").read_text(encoding="utf-8")
    assert "schedule:" in schedule_text
    assert "cron:" in schedule_text
    assert "service.benchmark" in schedule_text
    assert "--ci-safe" in schedule_text
    assert "--history-file" in schedule_text
    assert "actions/upload-artifact@v4" in schedule_text

    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "private-benchmark:" in ci_text
    assert "service.benchmark" in ci_text
    assert "--ci-safe" in ci_text

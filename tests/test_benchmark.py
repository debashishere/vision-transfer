import json
from pathlib import Path

import numpy as np
import pytest

from core.collection_manager import CollectionManager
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
from service.domain_adapter import DomainAdapter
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


def _make_representative_embedder(model_name: str = "representative-stub-v1"):
    """Deterministic multi-concept embedder injected through the evaluator/benchmark seam."""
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

    class _RepresentativeEmbedder:
        dimension = 512

        def __init__(self) -> None:
            self.model_name = model_name
            self.model = object()

        def initialize(self) -> None:
            return None

        def get_text_embedding(self, text: str) -> np.ndarray:
            return _encode_tokens(text)

        def get_embedding(self, image) -> np.ndarray:
            arr = np.asarray(image)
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

            shape_token = "mug"
            clasp_patch = arr[64:86, 56:78]
            has_clasp = bool(
                ((clasp_patch[:, :, 0] > 210) & (clasp_patch[:, :, 1] > 200) & (clasp_patch[:, :, 2] < 170)).any()
            )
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

    return _RepresentativeEmbedder()


def test_load_benchmark_returns_selected_split_items_sorted_by_id_without_governance_fields(
    tmp_path: Path,
):
    payload = _benchmark_payload()
    payload["items"] = list(reversed(payload["items"]))
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    manifest = load_benchmark(path, split="test")

    assert manifest["dataset_version"] == "catalog-2026-01"
    assert [item["item_id"] for item in manifest["items"]] == ["shoe-a", "shoe-b"]
    assert [q["query_id"] for q in manifest["queries"]] == ["q-a"]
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


@pytest.mark.parametrize("classification", ["restricted", "confidential"])
def test_load_benchmark_rejects_private_classification_marked_ci_safe(
    tmp_path: Path, classification: str
):
    payload = _benchmark_payload()
    payload["access"] = {"classification": classification, "ci_safe": True}
    path = tmp_path / "bad_access.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="ci_safe=false"):
        load_benchmark(path)


def test_load_benchmark_rejects_test_item_preceding_train_item(tmp_path: Path):
    payload = _benchmark_payload()
    payload["items"].append(
        {"item_id": "train-shoe", "group_id": "product-train", "split": "train", "captured_at": "2026-02-01"}
    )
    path = tmp_path / "bad_time.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="precede train"):
        load_benchmark(path)


def test_load_benchmark_rejects_validation_item_preceding_train_item(tmp_path: Path):
    payload = _benchmark_payload()
    payload["items"].extend(
        [
            {"item_id": "train-shoe", "group_id": "product-train", "split": "train", "captured_at": "2026-01-10"},
            {"item_id": "val-shoe", "group_id": "product-val", "split": "val", "captured_at": "2026-01-05"},
        ]
    )
    path = tmp_path / "bad_val_time.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="validation items must not precede train"):
        load_benchmark(path)


def test_load_benchmark_rejects_test_query_preceding_train_item(tmp_path: Path):
    payload = _benchmark_payload()
    for item in payload["items"]:
        item["captured_at"] = "2026-02-01"
    payload["items"].append(
        {"item_id": "train-shoe", "group_id": "product-train", "split": "train", "captured_at": "2026-01-10"}
    )
    payload["queries"][0]["captured_at"] = "2026-01-05"
    path = tmp_path / "bad_query_time.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="test query .* precede train"):
        load_benchmark(path)


def test_load_benchmark_rejects_out_of_range_disagreement_rate(tmp_path: Path):
    payload = _benchmark_payload()
    payload["annotation"]["disagreement_rate"] = 1.5
    path = tmp_path / "bad_ann.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="disagreement_rate"):
        load_benchmark(path)


def test_load_benchmark_rejects_missing_annotation_provenance(tmp_path: Path):
    payload = _benchmark_payload()
    payload["annotation"]["provenance"] = "   "
    path = tmp_path / "bad_prov.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="annotation.provenance"):
        load_benchmark(path)


def test_load_benchmark_rejects_hard_negative_with_positive_graded_relevance(tmp_path: Path):
    payload = _benchmark_payload()
    payload["queries"][0]["graded_relevance"]["shoe-b"] = 2
    path = tmp_path / "bad_hn.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="hard_negative_items"):
        load_benchmark(path)


def test_load_benchmark_rejects_relevant_item_also_marked_as_hard_negative(tmp_path: Path):
    payload = _benchmark_payload()
    payload["queries"][0]["hard_negative_items"] = ["shoe-a"]
    path = tmp_path / "bad_hn_overlap.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="relevant hard negative"):
        load_benchmark(path)


def test_load_benchmark_rejects_cross_split_query_reference(tmp_path: Path):
    payload = _benchmark_payload()
    payload["items"].append(
        {"item_id": "train-shoe", "group_id": "product-train", "split": "train", "captured_at": "2026-01-01"}
    )
    payload["queries"][0]["relevant_items"].append("train-shoe")
    path = tmp_path / "cross_split.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="outside split"):
        load_benchmark(path, split="test")


def test_load_benchmark_rejects_unknown_split(tmp_path: Path):
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(_benchmark_payload()), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="Unknown benchmark split"):
        load_benchmark(path, split="validation")


def test_load_benchmark_rejects_mismatched_declared_test_labels_digest(tmp_path: Path):
    payload = _benchmark_payload()
    payload["test_labels_digest"] = "sha256:0000000000000000"
    path = tmp_path / "bad_digest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkValidationError, match="test_labels_digest"):
        load_benchmark(path, split="test")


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
    tmp_path: Path,
):
    embedder = _make_representative_embedder()
    benchmark_path = Path("benchmarks/representative-v1/benchmark.json")

    first = run_benchmark_evaluation(
        benchmark_path=benchmark_path,
        storage_dir=tmp_path / "run1",
        model_version="clip-test-v1",
        git_commit="abc1234",
        ci_safe_mode=False,
        embedder=embedder,
    )
    second = run_benchmark_evaluation(
        benchmark_path=benchmark_path,
        storage_dir=tmp_path / "run2",
        model_version="clip-test-v1",
        git_commit="abc1234",
        ci_safe_mode=False,
        embedder=embedder,
    )

    assert first == second
    assert first["dataset_version"] == "representative-catalog-2026-01"
    assert first["query_count"] == 16
    assert first["labels_digest"].startswith("sha256:")
    assert "owner" not in first
    assert "access" not in first

    metrics = first["metrics"]
    assert metrics["mrr"] == 1.0
    assert metrics["group_recall_at_1"] == 1.0
    assert metrics["hard_negative_pass_rate"] == 1.0
    assert metrics["filter_correctness"] == 1.0
    assert metrics["outcome_correctness"] == 1.0
    assert metrics["test_pass_rate"] == 1.0
    assert metrics["metrics_by_modality"]["image"]["group_recall_at_1"] == 1.0
    assert metrics["metrics_by_modality"]["text"]["group_recall_at_1"] == 1.0
    assert metrics["ndcg_at_5"] >= 0.85
    assert metrics["ndcg_at_10"] >= 0.85


def test_run_benchmark_evaluation_applies_adapter_path_without_mutating_collection_adapter(
    tmp_path: Path,
):
    from PIL import Image

    img = tmp_path / "item.png"
    Image.new("RGB", (64, 64), (20, 60, 200)).save(img)

    v_item_a = np.zeros(512, dtype=np.float32)
    v_item_a[0] = 1.0
    v_item_b = np.zeros(512, dtype=np.float32)
    v_item_b[1] = 1.0

    class _AdapterSwapEmbedder:
        model_name = "stub-embedder"
        dimension = 512
        model = object()

        def initialize(self) -> None:
            return None

        def get_embedding(self, image) -> np.ndarray:
            return v_item_a

        def get_text_embedding(self, text: str) -> np.ndarray:
            return v_item_b

    bench = {
        "schema_version": "benchmark-v1",
        "dataset_version": "adapter-eval-v1",
        "collection_id": "adapter_eval_coll",
        "owner": "search-quality",
        "access": {"classification": "public", "ci_safe": True},
        "annotation": {"provenance": "reviewed", "annotator_count": 1, "disagreement_rate": 0.0},
        "items": [
            {
                "item_id": "item_a",
                "group_id": "grp_a",
                "split": "test",
                "captured_at": "2026-02-01",
                "image_path": str(img),
            },
            {
                "item_id": "item_b",
                "group_id": "grp_b",
                "split": "test",
                "captured_at": "2026-02-01",
                "image_path": str(img),
            },
        ],
        "queries": [
            {
                "query_id": "q_target_a",
                "split": "test",
                "modality": "text",
                "query": "target item a",
                "relevant_items": ["item_a"],
                "relevant_groups": ["grp_a"],
                "hard_negative_items": ["item_b"],
            }
        ],
    }
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    storage_dir = tmp_path / "storage"
    manager = CollectionManager(storage_dir=storage_dir, dimension=512)
    coll = manager.create_collection("adapter_eval_coll")
    coll.add_items(
        vectors=np.stack([v_item_a, v_item_b]),
        item_ids=["item_a", "item_b"],
        group_ids=["grp_a", "grp_b"],
    )

    # Adapter maps query/item subspace dim 0 <-> dim 1 so item_a aligns with text vector v_item_b
    adapter = DomainAdapter(dimension=512)
    with np.errstate(all="ignore"):
        import torch

        with torch.no_grad():
            adapter.fc.weight.zero_()
            adapter.fc.weight[0, 1] = 1.0
            adapter.fc.weight[1, 0] = 1.0
    adapter_file = tmp_path / "candidate.pt"
    adapter.save(adapter_file)

    embedder = _AdapterSwapEmbedder()
    baseline = run_benchmark_evaluation(
        benchmark_path=bench_path,
        storage_dir=storage_dir,
        seed_if_missing=False,
        use_adapter=False,
        embedder=embedder,
    )
    adapted = run_benchmark_evaluation(
        benchmark_path=bench_path,
        storage_dir=storage_dir,
        seed_if_missing=False,
        adapter_path=adapter_file,
        embedder=embedder,
    )

    assert baseline["metrics"]["recall_at_1"] == 0.0
    assert adapted["metrics"]["recall_at_1"] == 1.0
    assert coll.adapter is None


def test_evaluator_detects_hard_negative_ranking_failures(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    coll = manager.create_collection("hn_test_catalog")
    v_rel = np.zeros(512, dtype=np.float32)
    v_rel[0] = 1.0
    v_hn = np.zeros(512, dtype=np.float32)
    v_hn[1] = 1.0
    coll.add_items(
        vectors=np.stack([v_rel, v_hn]),
        item_ids=["relevant_shoe", "hard_neg_bag"],
        group_ids=["grp_rel", "grp_hn"],
    )

    class _HardNegativeQueryEmbedder:
        model_name = "hn-stub"
        dimension = 512

        def get_text_embedding(self, text: str) -> np.ndarray:
            return v_hn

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
        manager=manager,
        embedder=_HardNegativeQueryEmbedder(),
    )

    assert result["queries"][0]["hard_negative_hits"] == 1
    assert result["queries"][0]["hard_negative_passed"] is False
    assert result["metrics"]["hard_negative_pass_rate"] == 0.0
    assert result["metrics"]["test_pass_rate"] == 0.0


def test_private_benchmark_redacts_sensitive_data_in_ci_logs_artifacts_and_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    embedder = _make_representative_embedder()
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
        ],
        embedder=embedder,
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


def test_private_benchmark_redacts_missing_asset_path_and_ids_in_errors(tmp_path: Path):
    embedder = _make_representative_embedder()
    secret_img = tmp_path / "confidential_prototype_sku.png"
    bench_payload = {
        "schema_version": "benchmark-v1",
        "dataset_version": "private-err-2026-02",
        "collection_id": "private_secret_collection",
        "owner": "secret-owner",
        "access": {"classification": "restricted", "ci_safe": False},
        "annotation": {"provenance": "expert", "annotator_count": 1, "disagreement_rate": 0.0},
        "items": [
            {
                "item_id": "secret_sku_999",
                "group_id": "secret_grp_999",
                "split": "test",
                "captured_at": "2026-02-10",
                "image_path": str(secret_img),
            }
        ],
        "queries": [
            {
                "query_id": "secret_q_999",
                "split": "test",
                "modality": "text",
                "query": "secret sneakers",
                "relevant_items": ["secret_sku_999"],
                "relevant_groups": ["secret_grp_999"],
            }
        ],
    }
    bench_path = tmp_path / "private-err.json"
    bench_path.write_text(json.dumps(bench_payload), encoding="utf-8")

    with pytest.raises(FileNotFoundError) as exc_info:
        run_benchmark_evaluation(
            benchmark_path=bench_path,
            storage_dir=tmp_path / "storage_err",
            ci_safe_mode=True,
            embedder=embedder,
        )
    assert "confidential_prototype_sku.png" not in str(exc_info.value)

    # Error referencing item_id during seeding must also redact private item_id
    del bench_payload["items"][0]["image_path"]
    bench_no_img = tmp_path / "private-no-img.json"
    bench_no_img.write_text(json.dumps(bench_payload), encoding="utf-8")
    with pytest.raises(ValueError) as val_exc:
        run_benchmark_evaluation(
            benchmark_path=bench_no_img,
            storage_dir=tmp_path / "storage_err2",
            ci_safe_mode=True,
            embedder=embedder,
        )
    assert "secret_sku_999" not in str(val_exc.value)


def test_run_benchmark_evaluation_forces_redaction_for_restricted_benchmark_even_if_ci_safe_mode_false(
    tmp_path: Path,
):
    from PIL import Image

    embedder = _make_representative_embedder()
    secret_img = tmp_path / "restricted_shoe.png"
    Image.new("RGB", (64, 64), (30, 80, 200)).save(secret_img)

    private_payload = {
        "schema_version": "benchmark-v1",
        "dataset_version": "restricted-force-2026-02",
        "collection_id": "restricted_force_coll",
        "owner": "private-owner",
        "access": {"classification": "restricted", "ci_safe": False},
        "annotation": {"provenance": "expert", "annotator_count": 2, "disagreement_rate": 0.0},
        "items": [
            {
                "item_id": "restricted_item_1",
                "group_id": "restricted_grp_1",
                "split": "test",
                "captured_at": "2026-02-10",
                "image_path": str(secret_img),
            }
        ],
        "queries": [
            {
                "query_id": "restricted_q_1",
                "split": "test",
                "modality": "text",
                "query": "blue shoe",
                "relevant_items": ["restricted_item_1"],
                "relevant_groups": ["restricted_grp_1"],
            }
        ],
    }
    bench_path = tmp_path / "restricted.json"
    bench_path.write_text(json.dumps(private_payload), encoding="utf-8")

    result = run_benchmark_evaluation(
        benchmark_path=bench_path,
        storage_dir=tmp_path / "storage",
        ci_safe_mode=False,
        embedder=embedder,
    )

    assert result["redacted"] is True
    assert result["ci_safe"] is False
    assert "queries" not in result


def test_sanitize_evaluation_for_ci_redacts_adapter_paths_and_training_pair_ids():
    evaluation = {
        "dataset_version": "private-v1",
        "owner": "secret-team",
        "queries": [{"query_id": "q1"}],
        "adapter": {
            "path": "/private/storage/adapters/secret_adapter.pt",
            "persisted_path": "/private/storage/adapters/secret_adapter.pt",
            "training_pair_ids": ["pair-1", "pair-2"],
        },
        "metrics": {"recall_at_1": 1.0},
    }

    sanitized = sanitize_evaluation_for_ci(
        evaluation, ci_safe=False, classification="restricted"
    )

    assert sanitized["redacted"] is True
    assert "owner" not in sanitized
    assert "queries" not in sanitized
    assert sanitized["adapter"]["path"] == "secret_adapter.pt"
    assert sanitized["adapter"]["persisted_path"] == "secret_adapter.pt"
    assert sanitized["adapter"]["training_pair_ids"] == []
    assert sanitized["adapter"]["training_pair_count"] == 2


def test_benchmark_history_compares_non_zero_deltas_across_adapter_versions(
    tmp_path: Path,
):
    from PIL import Image
    import torch

    img = tmp_path / "item.png"
    Image.new("RGB", (64, 64), (20, 60, 200)).save(img)

    v_item_a = np.zeros(512, dtype=np.float32)
    v_item_a[0] = 1.0
    v_item_b = np.zeros(512, dtype=np.float32)
    v_item_b[1] = 1.0

    class _AdapterHistoryEmbedder:
        model_name = "clip-vit-b32"
        dimension = 512
        model = object()

        def initialize(self) -> None:
            return None

        def get_embedding(self, image) -> np.ndarray:
            return v_item_a

        def get_text_embedding(self, text: str) -> np.ndarray:
            return v_item_b

    bench = {
        "schema_version": "benchmark-v1",
        "dataset_version": "history-delta-v1",
        "collection_id": "history_delta_coll",
        "owner": "search-quality",
        "access": {"classification": "public", "ci_safe": True},
        "annotation": {"provenance": "reviewed", "annotator_count": 1, "disagreement_rate": 0.0},
        "items": [
            {
                "item_id": "item_a",
                "group_id": "grp_a",
                "split": "test",
                "captured_at": "2026-02-01",
                "image_path": str(img),
            },
            {
                "item_id": "item_b",
                "group_id": "grp_b",
                "split": "test",
                "captured_at": "2026-02-01",
                "image_path": str(img),
            },
        ],
        "queries": [
            {
                "query_id": "q_target_a",
                "split": "test",
                "modality": "text",
                "query": "target item a",
                "relevant_items": ["item_a"],
                "relevant_groups": ["grp_a"],
            }
        ],
    }
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    storage_dir = tmp_path / "storage"
    manager = CollectionManager(storage_dir=storage_dir, dimension=512)
    coll = manager.create_collection("history_delta_coll")
    coll.add_items(
        vectors=np.stack([v_item_a, v_item_b]),
        item_ids=["item_a", "item_b"],
        group_ids=["grp_a", "grp_b"],
    )

    adapter = DomainAdapter(dimension=512)
    with torch.no_grad():
        adapter.fc.weight.zero_()
        adapter.fc.weight[0, 1] = 1.0
        adapter.fc.weight[1, 0] = 1.0
    adapter_file = tmp_path / "adapter-v2.pt"
    adapter.save(adapter_file)

    embedder = _AdapterHistoryEmbedder()
    history_path = tmp_path / "artifacts" / "benchmark-history.jsonl"

    assert (
        benchmark_main(
            [
                "--benchmark",
                str(bench_path),
                "--split",
                "test",
                "--no-adapter",
                "--no-seed",
                "--storage-dir",
                str(storage_dir),
                "--model-version",
                "clip-v1",
                "--adapter-version",
                "none",
                "--git-commit",
                "commit-001",
                "--history-file",
                str(history_path),
            ],
            embedder=embedder,
        )
        == 0
    )

    comparison_output = tmp_path / "artifacts" / "comparison.json"
    assert (
        benchmark_main(
            [
                "--benchmark",
                str(bench_path),
                "--split",
                "test",
                "--no-seed",
                "--adapter-path",
                str(adapter_file),
                "--adapter-version",
                "adapter-v2",
                "--storage-dir",
                str(storage_dir),
                "--model-version",
                "clip-v1",
                "--git-commit",
                "commit-002",
                "--history-file",
                str(history_path),
                "--output",
                str(comparison_output),
            ],
            embedder=embedder,
        )
        == 0
    )

    payload = json.loads(comparison_output.read_text(encoding="utf-8"))
    comparison = payload["comparison"]
    assert comparison["run_count"] == 2
    assert comparison["labels_unchanged"] is True
    assert comparison["baseline"]["adapter_version"] == "none"
    assert comparison["current"]["adapter_version"] == "adapter-v2"
    assert comparison["deltas"]["recall_at_1"] == {"before": 0.0, "after": 1.0, "delta": 1.0}
    assert len(comparison["timeline"]) == 2


def test_append_benchmark_history_rejects_label_drift_for_same_dataset_and_split(tmp_path: Path):
    history_path = tmp_path / "history.jsonl"
    base_record = build_benchmark_run_record(
        {
            "dataset_version": "catalog-v1",
            "labels_digest": "sha256:aaaa",
            "model_version": "clip-v1",
            "git_commit": "c1",
            "collection_id": "cat",
            "query_count": 2,
            "metrics": {"recall_at_1": 0.5},
        },
        split="test",
    )
    append_benchmark_history(history_path, base_record)

    drifted_record = dict(base_record)
    drifted_record["labels_digest"] = "sha256:bbbb"
    with pytest.raises(BenchmarkValidationError, match="labels_digest changed"):
        append_benchmark_history(history_path, drifted_record)


def test_compare_benchmark_history_rejects_mixed_datasets_unless_filtered():
    records = [
        build_benchmark_run_record(
            {
                "dataset_version": "catalog-v1",
                "labels_digest": "sha256:aaaa",
                "metrics": {"recall_at_1": 0.5},
            },
            split="test",
        ),
        build_benchmark_run_record(
            {
                "dataset_version": "catalog-v2",
                "labels_digest": "sha256:bbbb",
                "metrics": {"recall_at_1": 0.8},
            },
            split="test",
        ),
    ]

    with pytest.raises(BenchmarkValidationError, match="multiple dataset_version or split"):
        compare_benchmark_history(records)


def test_benchmark_cli_compare_history_filters_by_dataset_version_and_split(tmp_path: Path):
    history_path = tmp_path / "history.jsonl"
    append_benchmark_history(
        history_path,
        build_benchmark_run_record(
            {
                "dataset_version": "catalog-v1",
                "labels_digest": "sha256:aaaa",
                "model_version": "clip-v1",
                "metrics": {"recall_at_1": 0.4},
            },
            split="test",
            recorded_at="2026-01-01T00:00:00+00:00",
        ),
    )
    append_benchmark_history(
        history_path,
        build_benchmark_run_record(
            {
                "dataset_version": "catalog-v2",
                "labels_digest": "sha256:bbbb",
                "model_version": "clip-v2",
                "metrics": {"recall_at_1": 0.9},
            },
            split="train",
            recorded_at="2026-01-02T00:00:00+00:00",
        ),
    )
    append_benchmark_history(
        history_path,
        build_benchmark_run_record(
            {
                "dataset_version": "catalog-v1",
                "labels_digest": "sha256:aaaa",
                "model_version": "clip-v2",
                "metrics": {"recall_at_1": 0.75},
            },
            split="test",
            recorded_at="2026-01-03T00:00:00+00:00",
        ),
    )

    standalone_output = tmp_path / "artifacts" / "standalone-comparison.json"
    assert (
        benchmark_main(
            [
                "--compare-history",
                str(history_path),
                "--dataset-version",
                "catalog-v1",
                "--split",
                "test",
                "--output",
                str(standalone_output),
            ]
        )
        == 0
    )
    standalone_payload = json.loads(standalone_output.read_text(encoding="utf-8"))
    assert standalone_payload["run_count"] == 2
    assert standalone_payload["dataset_version"] == "catalog-v1"
    assert standalone_payload["split"] == "test"
    assert standalone_payload["labels_unchanged"] is True
    assert standalone_payload["deltas"]["recall_at_1"]["delta"] == pytest.approx(0.35)


def test_evaluator_cli_supports_benchmark_flag(tmp_path: Path):
    from service import evaluator

    embedder = _make_representative_embedder()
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
        ],
        embedder=embedder,
    )
    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["dataset_version"] == "representative-catalog-2026-01"
    assert payload["model_version"] == "clip-cli-bench"
    assert payload["benchmark"]["split"] == "test"
    assert payload["metrics"]["group_recall_at_1"] == 1.0


def test_representative_training_pairs_target_only_train_split_and_train_adapter(tmp_path: Path):
    from service.evaluator import compare_adapter_to_baseline, seed_collection_from_manifest

    benchmark_path = Path("benchmarks/representative-v1/benchmark.json")
    pairs_path = Path("benchmarks/representative-v1/training-pairs.json")
    train_manifest = load_benchmark(benchmark_path, split="train")
    test_manifest = load_benchmark(benchmark_path, split="test")
    pairs_payload = json.loads(pairs_path.read_text(encoding="utf-8"))

    train_item_ids = {item["item_id"] for item in train_manifest["items"]}
    test_item_ids = {item["item_id"] for item in test_manifest["items"]}
    pair_item_ids = {pair["item_id"] for pair in pairs_payload["training_pairs"]}

    assert pair_item_ids <= train_item_ids
    assert pair_item_ids.isdisjoint(test_item_ids)

    embedder = _make_representative_embedder()
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    seed_collection_from_manifest(train_manifest, manager=manager, embedder=embedder)

    comparison = compare_adapter_to_baseline(
        manifest=train_manifest,
        training_pairs=pairs_path,
        epochs=2,
        manager=manager,
        embedder=embedder,
    )
    assert comparison["base_model_frozen"] is True
    assert comparison["adapter"]["training_pairs_version"] == "representative-train-pairs-2026-01"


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

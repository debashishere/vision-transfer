import json
from pathlib import Path

import numpy as np
import pytest

from core.collection_manager import collection_manager
from core.engine import engine
from service.evaluator import (
    compare_adapter_to_baseline,
    evaluate_benchmark,
    evaluate_manifest,
    load_manifest,
    run_manifest_evaluation,
    write_metrics_artifact,
)


class _DeterministicColorEmbedder:
    model_name = "deterministic-color-test-v1"
    dimension = 512
    model = object()

    def initialize(self) -> None:
        return None

    def get_text_embedding(self, text: str) -> np.ndarray:
        lowered = text.lower()
        for color in ("blue", "red", "green"):
            if color in lowered:
                return _color_vector(color)
        return np.zeros(512, dtype=np.float32)

    def get_embedding(self, image) -> np.ndarray:
        r, g, b = image.getpixel((0, 0))[:3]
        if b >= r and b >= g and b > 0:
            return _color_vector("blue")
        if r >= g and r >= b and r > 0:
            return _color_vector("red")
        if g >= r and g >= b and g > 0:
            return _color_vector("green")
        return np.zeros(512, dtype=np.float32)


def test_evaluator_accepts_injected_embedder_and_manager_without_globals(tmp_path: Path):
    from core.collection_manager import CollectionManager

    embedder = _DeterministicColorEmbedder()
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="injected_catalog")
    collection.add_items(
        vectors=np.stack([_color_vector("blue"), _color_vector("red")]),
        item_ids=["blue_fixture_001", "red_fixture_001"],
        group_ids=["blue_product", "red_product"],
        metadatas=[{"category": "footwear"}, {"category": "footwear"}],
    )

    result = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "injected_catalog",
            "queries": [
                {
                    "query_id": "q_blue_text",
                    "modality": "text",
                    "query": "blue footwear",
                    "relevant_items": ["blue_fixture_001"],
                    "relevant_groups": ["blue_product"],
                    "filter": {"category": "footwear"},
                }
            ],
        },
        manager=manager,
        embedder=embedder,
    )

    assert result["model_version"] == "deterministic-color-test-v1"
    assert result["queries"][0]["ranked_items"][0]["item_id"] == "blue_fixture_001"
    assert result["metrics"]["recall_at_1"] == 1.0


class _VectorEmbedder:
    model_name = "vector-test-v1"
    dimension = 512
    model = object()

    def __init__(self, vector: np.ndarray):
        self._vector = vector

    def initialize(self) -> None:
        return None

    def get_text_embedding(self, text: str) -> np.ndarray:
        return self._vector

    def get_embedding(self, image) -> np.ndarray:
        return self._vector


@pytest.fixture
def isolated_catalog(tmp_path: Path):
    from core.collection_manager import CollectionManager

    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="fixture_catalog")
    red_vec = np.array([0.8, 0.2] + [0.0] * 510, dtype=np.float32)
    red_vec /= np.linalg.norm(red_vec)
    collection.add_items(
        vectors=np.stack([_color_vector("blue"), red_vec, _color_vector("green")]),
        item_ids=["blue_fixture_001", "red_fixture_001", "green_fixture_001"],
        group_ids=["blue_product", "red_product", "green_product"],
        metadatas=[
            {"color": "blue", "category": "footwear", "price": 120},
            {"color": "red", "category": "footwear", "price": 95},
            {"color": "green", "category": "accessory", "price": 60},
        ],
    )
    return collection, manager, _DeterministicColorEmbedder()


@pytest.fixture
def fixture_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    collection = collection_manager.create_collection(collection_id="fixture_catalog")
    red_vec = np.array([0.8, 0.2] + [0.0] * 510, dtype=np.float32)
    red_vec /= np.linalg.norm(red_vec)
    vectors = np.stack(
        [
            _color_vector("blue"),
            red_vec,
            _color_vector("green"),
        ]
    )

    collection.add_items(
        vectors=vectors,
        item_ids=["blue_fixture_001", "red_fixture_001", "green_fixture_001"],
        group_ids=["blue_product", "red_product", "green_product"],
        metadatas=[
            {"color": "blue", "category": "footwear"},
            {"color": "red", "category": "footwear"},
            {"color": "green", "category": "accessory"},
        ],
    )

    def fake_text_embedding(text: str):
        lowered = text.lower()
        if "blue" in lowered:
            return np.array([1.0] + [0.0] * 511, dtype=np.float32)
        if "red" in lowered:
            return np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32)
        if "green" in lowered:
            return np.array([0.0, 0.0, 1.0] + [0.0] * 509, dtype=np.float32)
        return np.array([0.0] * 512, dtype=np.float32)

    monkeypatch.setattr(engine, "get_text_embedding", fake_text_embedding)
    return collection


def test_evaluator_ranks_the_expected_fixture_first(fixture_catalog):
    manifest = {
        "dataset_version": "smoke-v1",
        "collection_id": "fixture_catalog",
        "queries": [
            {
                "query_id": "q_blue_001",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001"],
                "relevant_groups": ["blue_product"],
                "filter": {"category": "footwear"},
            },
            {
                "query_id": "q_red_001",
                "modality": "text",
                "query": "red footwear",
                "relevant_items": ["red_fixture_001"],
                "relevant_groups": ["red_product"],
                "filter": {"category": "footwear"},
            },
        ],
    }

    result = evaluate_manifest(manifest=manifest, collection_id="fixture_catalog")

    assert result["dataset_version"] == "smoke-v1"
    assert result["query_count"] == 2
    assert result["queries"][0]["ranked_items"][0]["item_id"] == "blue_fixture_001"
    assert result["queries"][1]["ranked_items"][0]["item_id"] == "red_fixture_001"
    assert result["metrics"]["recall_at_1"] >= 1.0
    assert result["metrics"]["recall_at_1_by_modality"] == {"text": 1.0}
    assert result["metrics"]["filter_correctness"] == 1.0
    assert result["metrics"]["test_pass_rate"] == 1.0


def test_evaluator_writes_json_artifact_and_is_deterministic(tmp_path: Path, fixture_catalog):
    manifest = {
        "dataset_version": "smoke-v1",
        "collection_id": "fixture_catalog",
        "queries": [
            {
                "query_id": "q_blue_001",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001"],
                "relevant_groups": ["blue_product"],
                "filter": {"category": "footwear"},
            }
        ],
    }

    output_path = tmp_path / "artifacts" / "metrics.json"
    first = evaluate_manifest(manifest=manifest, collection_id="fixture_catalog")
    write_metrics_artifact(first, output_path)

    with output_path.open("r", encoding="utf-8") as handle:
        on_disk = json.load(handle)

    second = evaluate_manifest(manifest=manifest, collection_id="fixture_catalog")
    assert on_disk["dataset_version"] == "smoke-v1"
    assert on_disk["metrics"] == second["metrics"]
    assert on_disk["collection_id"] == "fixture_catalog"


def test_evaluator_reports_group_recall_and_graded_ndcg(fixture_catalog):
    manifest = {
        "dataset_version": "benchmark-v1",
        "collection_id": "fixture_catalog",
        "queries": [
            {
                "query_id": "q_blue_graded",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001", "red_fixture_001"],
                "relevant_groups": ["blue_product"],
                "graded_relevance": {"blue_fixture_001": 3, "red_fixture_001": 1},
            }
        ],
    }

    result = evaluate_manifest(manifest=manifest, collection_id="fixture_catalog")

    assert result["queries"][0]["group_recall_at_1"] == 1.0
    assert result["queries"][0]["ndcg_at_5"] == 1.0
    assert result["metrics"]["group_recall_at_1"] == 1.0
    assert result["metrics"]["ndcg_at_5"] == 1.0


def test_evaluate_benchmark_runs_a_validated_split(tmp_path: Path, fixture_catalog):
    benchmark = {
        "schema_version": "benchmark-v1",
        "dataset_version": "catalog-2026-01",
        "owner": "search-quality",
        "access": {"classification": "restricted", "ci_safe": False},
        "annotation": {
            "provenance": "reviewed",
            "annotator_count": 2,
            "disagreement_rate": 0.0,
        },
        "items": [
            {"item_id": "blue_fixture_001", "group_id": "blue_product", "split": "test", "captured_at": "2026-01-01"}
        ],
        "queries": [
            {
                "query_id": "q-blue",
                "split": "test",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001"],
                "relevant_groups": ["blue_product"],
            }
        ],
    }
    benchmark_path = tmp_path / "representative.json"
    benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")

    result = evaluate_benchmark(benchmark_path, collection_id="fixture_catalog")

    assert result["dataset_version"] == "catalog-2026-01"
    assert result["metrics"]["recall_at_1"] == 1.0
    assert "owner" not in result
    assert "access" not in result


def test_adapter_comparison_freezes_and_preserves_injected_embedder_base_model(tmp_path: Path):
    import torch
    from core.collection_manager import CollectionManager

    class _TrainableBaseModelEmbedder:
        model_name = "trainable-base-test-v1"
        dimension = 512

        def __init__(self):
            self.model = torch.nn.Linear(8, 8)
            assert all(p.requires_grad for p in self.model.parameters())

        def get_text_embedding(self, text: str) -> np.ndarray:
            vec = np.zeros(512, dtype=np.float32)
            if "sapphire" in text.lower():
                vec[0] = 0.98
                vec[1] = 0.2
                vec /= np.linalg.norm(vec)
                return vec
            vec[1] = 1.0
            return vec

    embedder = _TrainableBaseModelEmbedder()
    before_weights = [p.detach().clone() for p in embedder.model.parameters()]
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="freeze_check_catalog")
    v_blue = np.zeros(512, dtype=np.float32)
    v_blue[0], v_blue[1] = 0.6, 0.8
    v_red = np.zeros(512, dtype=np.float32)
    v_red[0] = 1.0
    collection.add_items(vectors=np.stack([v_blue, v_red]), item_ids=["blue_001", "red_001"])

    result = compare_adapter_to_baseline(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "freeze_check_catalog",
            "queries": [
                {
                    "query_id": "q_sapphire",
                    "modality": "text",
                    "query": "sapphire footwear",
                    "relevant_items": ["blue_001"],
                }
            ],
        },
        training_pairs=[{"pair_id": "pair-1", "item_id": "blue_001", "text": "pure_blue"}],
        epochs=15,
        learning_rate=0.1,
        manager=manager,
        embedder=embedder,
    )

    assert result["base_model_frozen"] is True
    assert all(not p.requires_grad for p in embedder.model.parameters())
    assert all(torch.equal(b, c) for b, c in zip(before_weights, embedder.model.parameters()))


def test_adapter_comparison_rejects_metric_regression_without_persisting(isolated_catalog):
    _, manager, embedder = isolated_catalog
    manifest = {
        "dataset_version": "smoke-v1",
        "collection_id": "fixture_catalog",
        "queries": [
            {
                "query_id": "q_blue_001",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001"],
                "filter": {"category": "footwear"},
            },
            {
                "query_id": "q_red_001",
                "modality": "text",
                "query": "red footwear",
                "relevant_items": ["red_fixture_001"],
                "filter": {"category": "footwear"},
            },
        ],
    }

    result = compare_adapter_to_baseline(
        manifest=manifest,
        training_pairs=[
            {"pair_id": "pair-blue-to-red-v1", "item_id": "blue_fixture_001", "text": "red"}
        ],
        epochs=15,
        learning_rate=0.05,
        protected_metrics={"recall_at_1": 0.0},
        manager=manager,
        embedder=embedder,
    )

    assert result["baseline"]["metrics"]["recall_at_1"] == 1.0
    assert result["selection"]["status"] == "rejected"
    assert result["selection"]["rollback_applied"] is True
    assert result["selection"]["violations"][0]["metric"] == "recall_at_1"
    assert result["adapter"]["persisted"] is False
    post_eval = evaluate_manifest(manifest=manifest, use_adapter=True, manager=manager, embedder=embedder)
    assert post_eval["metrics"]["recall_at_1"] == 1.0


def test_adapter_comparison_approves_improvement_and_persists_adapter_behavior(tmp_path: Path):
    from core.collection_manager import CollectionManager

    class _SapphireEmbedder:
        model_name = "sapphire-test-v1"
        dimension = 512
        model = object()

        def get_text_embedding(self, text: str) -> np.ndarray:
            vec = np.zeros(512, dtype=np.float32)
            if "sapphire" in text.lower():
                vec[0] = 0.98
                vec[1] = 0.2
                vec /= np.linalg.norm(vec)
                return vec
            if "pure_blue" in text.lower():
                vec[1] = 1.0
                return vec
            return vec

    embedder = _SapphireEmbedder()
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="adapter_approve_catalog")
    v_blue = np.zeros(512, dtype=np.float32)
    v_blue[0], v_blue[1] = 0.6, 0.8
    v_red = np.zeros(512, dtype=np.float32)
    v_red[0] = 1.0
    collection.add_items(
        vectors=np.stack([v_blue, v_red]),
        item_ids=["blue_fixture_001", "red_fixture_001"],
        group_ids=["blue_product", "red_product"],
        metadatas=[{"category": "footwear"}, {"category": "footwear"}],
    )

    manifest = {
        "dataset_version": "smoke-v1",
        "collection_id": "adapter_approve_catalog",
        "queries": [
            {
                "query_id": "q_sapphire",
                "modality": "text",
                "query": "sapphire footwear",
                "relevant_items": ["blue_fixture_001"],
                "filter": {"category": "footwear"},
            }
        ],
    }

    result = compare_adapter_to_baseline(
        manifest=manifest,
        training_pairs=[
            {"pair_id": "pair-sapphire-v1", "item_id": "blue_fixture_001", "text": "pure_blue"}
        ],
        epochs=25,
        learning_rate=0.1,
        protected_metrics={"recall_at_1": 0.0, "mrr": 0.0, "filter_correctness": 0.0},
        manager=manager,
        embedder=embedder,
    )

    assert result["baseline"]["metrics"]["recall_at_1"] == 0.0
    assert result["adapted"]["metrics"]["recall_at_1"] == 1.0
    assert result["metrics_comparison"]["recall_at_1"] == {"before": 0.0, "after": 1.0, "delta": 1.0}
    assert result["selection"]["status"] == "approved"
    assert result["selection"]["approved"] is True
    assert result["selection"]["rollback_applied"] is False

    rehydrated = CollectionManager(storage_dir=tmp_path, dimension=512)
    rehydrated.rehydrate_all()
    persisted_eval = evaluate_manifest(
        manifest=manifest, use_adapter=True, manager=rehydrated, embedder=embedder
    )
    assert persisted_eval["metrics"]["recall_at_1"] == 1.0


def test_adapter_comparison_records_training_metadata_and_pair_ids(tmp_path: Path):
    from core.collection_manager import CollectionManager

    class _SapphireEmbedder:
        model_name = "sapphire-test-v1"
        dimension = 512
        model = object()

        def get_text_embedding(self, text: str) -> np.ndarray:
            vec = np.zeros(512, dtype=np.float32)
            if "sapphire" in text.lower():
                vec[0] = 0.98
                vec[1] = 0.2
                vec /= np.linalg.norm(vec)
                return vec
            vec[1] = 1.0
            return vec

    embedder = _SapphireEmbedder()
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="metadata_catalog")
    v_blue = np.zeros(512, dtype=np.float32)
    v_blue[0], v_blue[1] = 0.6, 0.8
    v_red = np.zeros(512, dtype=np.float32)
    v_red[0] = 1.0
    collection.add_items(vectors=np.stack([v_blue, v_red]), item_ids=["blue_fixture_001", "red_fixture_001"])

    result = compare_adapter_to_baseline(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "metadata_catalog",
            "queries": [
                {
                    "query_id": "q_sapphire",
                    "modality": "text",
                    "query": "sapphire footwear",
                    "relevant_items": ["blue_fixture_001"],
                }
            ],
        },
        training_pairs={
            "schema_version": "training-pairs-v1",
            "dataset_version": "pairs-2026-01",
            "training_pairs": [
                {"pair_id": "pair-sapphire-v1", "item_id": "blue_fixture_001", "text": "pure_blue"}
            ],
        },
        epochs=25,
        learning_rate=0.1,
        manager=manager,
        embedder=embedder,
    )

    assert result["adapter"]["source"] == "trained"
    assert result["adapter"]["epochs"] == 25
    assert result["adapter"]["learning_rate"] == 0.1
    assert result["adapter"]["training_pairs_version"] == "pairs-2026-01"
    assert result["adapter"]["training_pair_ids"] == ["pair-sapphire-v1"]
    assert result["adapter"]["persisted"] is True
    assert result["adapter"]["persisted_path"] == result["adapter"]["path"]


def test_adapter_comparison_rejects_cross_metric_regression_and_rolls_back_existing_adapter(
    tmp_path: Path,
):
    from PIL import Image
    from core.collection_manager import CollectionManager
    from service.domain_adapter import DomainAdapter

    class _CrossModalEmbedder:
        model_name = "cross-modal-test-v1"
        dimension = 512
        model = object()

        def get_text_embedding(self, text: str) -> np.ndarray:
            lowered = text.lower()
            vec = np.zeros(512, dtype=np.float32)
            if "pure_blue" in lowered:
                vec[0] = 1.0
                return vec
            if "blue" in lowered:
                vec[1] = 0.98
                vec[0] = 0.2
                vec /= np.linalg.norm(vec)
                return vec
            return vec

        def get_embedding(self, image) -> np.ndarray:
            vec = np.zeros(512, dtype=np.float32)
            vec[1] = 1.0
            return vec

    embedder = _CrossModalEmbedder()
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="cross_metric_catalog")
    v_blue = np.zeros(512, dtype=np.float32)
    v_blue[0] = 1.0
    v_red = np.zeros(512, dtype=np.float32)
    v_red[1] = 1.0
    collection.add_items(
        vectors=np.stack([v_blue, v_red]),
        item_ids=["blue_fixture_001", "red_fixture_001"],
        group_ids=["blue_product", "red_product"],
        metadatas=[{"category": "footwear"}, {"category": "footwear"}],
    )
    collection.save_adapter(DomainAdapter(dimension=512))

    img_path = tmp_path / "red_query.png"
    Image.new("RGB", (8, 8), color=(255, 0, 0)).save(img_path)

    manifest = {
        "dataset_version": "smoke-v1",
        "collection_id": "cross_metric_catalog",
        "queries": [
            {
                "query_id": "q_text_blue",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001"],
                "filter": {"category": "footwear"},
            },
            {
                "query_id": "q_image_red",
                "modality": "image",
                "image_path": str(img_path),
                "relevant_items": ["red_fixture_001"],
                "filter": {"category": "footwear"},
            },
        ],
    }

    before_eval = evaluate_manifest(
        manifest=manifest, use_adapter=True, manager=manager, embedder=embedder
    )
    assert before_eval["metrics"]["metrics_by_modality"]["text"]["recall_at_1"] == 0.0
    assert before_eval["metrics"]["metrics_by_modality"]["image"]["recall_at_1"] == 1.0

    # Training pulls dim 1 toward dim 0: improves text_recall_at_1 (0 -> 1)
    # while breaking image_recall_at_1 (1 -> 0).
    result = compare_adapter_to_baseline(
        manifest=manifest,
        training_pairs=[
            {"pair_id": "pair-pull-to-blue", "item_id": "red_fixture_001", "text": "pure_blue"},
        ],
        epochs=20,
        learning_rate=0.1,
        protected_metrics={"text_recall_at_1": 0.0, "image_recall_at_1": 0.0},
        manager=manager,
        embedder=embedder,
    )

    assert result["metrics_comparison"]["text_recall_at_1"]["delta"] > 0.0
    assert result["metrics_comparison"]["image_recall_at_1"]["delta"] < 0.0
    assert result["selection"]["status"] == "rejected"
    assert result["selection"]["rollback_applied"] is True
    assert any(v["metric"] == "image_recall_at_1" for v in result["selection"]["violations"])

    after_eval = evaluate_manifest(
        manifest=manifest, use_adapter=True, manager=manager, embedder=embedder
    )
    assert after_eval["metrics"] == before_eval["metrics"]

    rehydrated = CollectionManager(storage_dir=tmp_path, dimension=512)
    rehydrated.rehydrate_all()
    persisted_eval = evaluate_manifest(
        manifest=manifest, use_adapter=True, manager=rehydrated, embedder=embedder
    )
    assert persisted_eval["metrics"] == before_eval["metrics"]


def test_adapter_comparison_marks_inconclusive_without_persisting(isolated_catalog):
    _, manager, embedder = isolated_catalog
    manifest = {
        "dataset_version": "smoke-v1",
        "collection_id": "fixture_catalog",
        "queries": [
            {
                "query_id": "q_blue_001",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001"],
                "filter": {"category": "footwear"},
            }
        ],
    }

    result = compare_adapter_to_baseline(
        manifest=manifest,
        training_pairs=[{"pair_id": "pair-noop", "item_id": "blue_fixture_001", "text": "blue"}],
        epochs=5,
        learning_rate=0.01,
        manager=manager,
        embedder=embedder,
    )

    assert result["baseline"]["metrics"]["recall_at_1"] == 1.0
    assert result["adapted"]["metrics"]["recall_at_1"] == 1.0
    assert result["selection"]["status"] == "inconclusive"
    assert result["selection"]["approved"] is False
    assert result["selection"]["rollback_applied"] is True
    assert result["adapter"]["persisted"] is False


def test_adapter_comparison_rejects_when_base_model_is_mutated(tmp_path: Path):
    import torch
    from core.collection_manager import CollectionManager

    class _MutatingEmbedder:
        model_name = "mutating-boundary-v1"
        dimension = 512

        def __init__(self):
            self.model = torch.nn.Linear(4, 4)
            self._mutate_on_encode = False

        def get_text_embedding(self, text: str) -> np.ndarray:
            if self._mutate_on_encode:
                with torch.no_grad():
                    self.model.weight.add_(1.0)
            vec = np.zeros(512, dtype=np.float32)
            vec[0] = 1.0
            return vec

    embedder = _MutatingEmbedder()
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="mutated_base_catalog")
    v_blue = np.zeros(512, dtype=np.float32)
    v_blue[0] = 1.0
    collection.add_items(vectors=np.stack([v_blue]), item_ids=["blue_fixture_001"])

    embedder._mutate_on_encode = True
    result = compare_adapter_to_baseline(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "mutated_base_catalog",
            "queries": [
                {
                    "query_id": "q_blue_001",
                    "modality": "text",
                    "query": "blue",
                    "relevant_items": ["blue_fixture_001"],
                }
            ],
        },
        training_pairs=[{"pair_id": "pair-1", "item_id": "blue_fixture_001", "text": "blue"}],
        manager=manager,
        embedder=embedder,
    )

    assert result["base_model_frozen"] is False
    assert result["selection"]["status"] == "rejected"
    assert result["selection"]["rollback_applied"] is True
    assert any(v["metric"] == "base_model_frozen" for v in result["selection"]["violations"])
    assert result["adapter"]["persisted"] is False


def test_adapter_comparison_respects_nonzero_regression_tolerance(tmp_path: Path):
    from PIL import Image
    from core.collection_manager import CollectionManager

    class _TradeoffEmbedder:
        model_name = "tradeoff-test-v1"
        dimension = 512
        model = object()

        def get_text_embedding(self, text: str) -> np.ndarray:
            vec = np.zeros(512, dtype=np.float32)
            if "pure_blue" in text.lower():
                vec[0] = 1.0
                return vec
            vec[1] = 0.98
            vec[0] = 0.2
            vec /= np.linalg.norm(vec)
            return vec

        def get_embedding(self, image) -> np.ndarray:
            vec = np.zeros(512, dtype=np.float32)
            vec[1] = 1.0
            return vec

    embedder = _TradeoffEmbedder()
    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="tolerance_catalog")
    v_blue = np.zeros(512, dtype=np.float32)
    v_blue[0] = 1.0
    v_red = np.zeros(512, dtype=np.float32)
    v_red[1] = 1.0
    collection.add_items(
        vectors=np.stack([v_blue, v_red]),
        item_ids=["blue_fixture_001", "red_fixture_001"],
    )

    img_path = tmp_path / "red_query.png"
    Image.new("RGB", (8, 8), color=(255, 0, 0)).save(img_path)

    # 3 queries: 1 text query that improves (0->1) and 2 image queries where one drops?
    # Better: 2 image queries (red passes, blue fails? No, 1 text fails -> passes (+1),
    # 1 image passes -> fails (-1) => overall recall_at_1 delta = 0.0, text +1.0, image -1.0).
    # With a 2nd image query that stays passing, image_recall_at_1 drops by 0.5 (1.0 -> 0.5),
    # while text_recall_at_1 improves by 1.0 (0.0 -> 1.0).
    v_green = np.zeros(512, dtype=np.float32)
    v_green[2] = 1.0
    collection.add_items(vectors=np.stack([v_green]), item_ids=["green_fixture_001"])

    img_green_path = tmp_path / "green_query.png"
    Image.new("RGB", (8, 8), color=(0, 255, 0)).save(img_green_path)

    class _GreenAwareTradeoffEmbedder(_TradeoffEmbedder):
        def get_embedding(self, image) -> np.ndarray:
            _, g, _ = image.getpixel((0, 0))[:3]
            vec = np.zeros(512, dtype=np.float32)
            vec[2 if g > 0 else 1] = 1.0
            return vec

    manifest = {
        "dataset_version": "smoke-v1",
        "collection_id": "tolerance_catalog",
        "queries": [
            {
                "query_id": "q_text_blue",
                "modality": "text",
                "query": "blue footwear",
                "relevant_items": ["blue_fixture_001"],
            },
            {
                "query_id": "q_image_red",
                "modality": "image",
                "image_path": str(img_path),
                "relevant_items": ["red_fixture_001"],
            },
            {
                "query_id": "q_image_green",
                "modality": "image",
                "image_path": str(img_green_path),
                "relevant_items": ["green_fixture_001"],
            },
        ],
    }

    strict = compare_adapter_to_baseline(
        manifest=manifest,
        training_pairs=[{"pair_id": "p1", "item_id": "red_fixture_001", "text": "pure_blue"}],
        epochs=20,
        learning_rate=0.1,
        protected_metrics={"image_recall_at_1": 0.4},
        manager=manager,
        embedder=_GreenAwareTradeoffEmbedder(),
    )
    assert strict["metrics_comparison"]["image_recall_at_1"]["delta"] == pytest.approx(-0.5)
    assert strict["selection"]["status"] == "rejected"

    tolerant = compare_adapter_to_baseline(
        manifest=manifest,
        training_pairs=[{"pair_id": "p1", "item_id": "red_fixture_001", "text": "pure_blue"}],
        epochs=20,
        learning_rate=0.1,
        protected_metrics={"image_recall_at_1": 0.5},
        manager=manager,
        embedder=_GreenAwareTradeoffEmbedder(),
    )
    assert tolerant["selection"]["status"] == "approved"


def test_adapter_comparison_can_finetune_loaded_adapter_path(tmp_path: Path):
    from core.collection_manager import CollectionManager
    from service.domain_adapter import DomainAdapter

    class _SapphireEmbedder:
        model_name = "sapphire-test-v1"
        dimension = 512
        model = object()

        def get_text_embedding(self, text: str) -> np.ndarray:
            vec = np.zeros(512, dtype=np.float32)
            if "sapphire" in text.lower():
                vec[0], vec[1] = 0.98, 0.2
                vec /= np.linalg.norm(vec)
                return vec
            vec[1] = 1.0
            return vec

    adapter_file = tmp_path / "seed_adapter.pt"
    DomainAdapter(dimension=512).save(adapter_file)

    manager = CollectionManager(storage_dir=tmp_path / "store", dimension=512)
    collection = manager.create_collection(collection_id="finetune_loaded_catalog")
    v_blue = np.zeros(512, dtype=np.float32)
    v_blue[0], v_blue[1] = 0.6, 0.8
    v_red = np.zeros(512, dtype=np.float32)
    v_red[0] = 1.0
    collection.add_items(vectors=np.stack([v_blue, v_red]), item_ids=["blue_001", "red_001"])

    result = compare_adapter_to_baseline(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "finetune_loaded_catalog",
            "queries": [
                {
                    "query_id": "q_sapphire",
                    "modality": "text",
                    "query": "sapphire",
                    "relevant_items": ["blue_001"],
                }
            ],
        },
        training_pairs=[{"pair_id": "p-ft", "item_id": "blue_001", "text": "pure_blue"}],
        adapter_path=adapter_file,
        train_adapter=True,
        epochs=25,
        learning_rate=0.1,
        manager=manager,
        embedder=_SapphireEmbedder(),
    )

    assert result["adapter"]["source"] == "trained"
    assert result["adapter"]["path"] == str(adapter_file)
    assert result["adapter"]["epochs"] == 25
    assert result["selection"]["status"] == "approved"


def test_adapter_comparison_reads_training_config_and_version_from_pairs_payload(tmp_path: Path):
    from core.collection_manager import CollectionManager

    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="pairs_meta_catalog")
    collection.add_items(vectors=np.stack([_color_vector("blue")]), item_ids=["blue_fixture_001"])

    pairs_file = tmp_path / "pairs.json"
    pairs_file.write_text(
        json.dumps(
            {
                "schema_version": "training-pairs-v1",
                "dataset_version": "pairs-from-file-v1",
                "collection_id": "pairs_meta_catalog",
                "epochs": 4,
                "learning_rate": 0.02,
                "training_pairs": [
                    {"pair_id": "p-file-001", "item_id": "blue_fixture_001", "text": "blue"}
                ],
            }
        ),
        encoding="utf-8",
    )

    result = compare_adapter_to_baseline(
        manifest={
            "dataset_version": "smoke-v1",
            "queries": [
                {
                    "query_id": "q_blue",
                    "modality": "text",
                    "query": "blue",
                    "relevant_items": ["blue_fixture_001"],
                }
            ],
        },
        training_pairs=pairs_file,
        training_pairs_version="override-v2",
        manager=manager,
        embedder=_DeterministicColorEmbedder(),
    )

    assert result["collection_id"] == "pairs_meta_catalog"
    assert result["adapter"]["epochs"] == 4
    assert result["adapter"]["learning_rate"] == 0.02
    assert result["adapter"]["training_pairs_version"] == "override-v2"


def test_adapter_comparison_validates_empty_pairs_and_cli_rejects_bad_metric_flag(tmp_path: Path):
    from core.collection_manager import CollectionManager
    from service import evaluator

    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="validation_catalog")
    collection.add_items(vectors=np.stack([_color_vector("blue")]), item_ids=["blue_fixture_001"])

    with pytest.raises(ValueError, match="training_pairs must not be empty"):
        compare_adapter_to_baseline(
            manifest={"collection_id": "validation_catalog", "queries": []},
            training_pairs=[],
            manager=manager,
            embedder=_DeterministicColorEmbedder(),
        )

    with pytest.raises(SystemExit) as exc_info:
        evaluator.main(
            [
                "--manifest",
                "ci/fixtures/smoke-manifest.json",
                "--training-pairs",
                "ci/fixtures/smoke-training-pairs.json",
                "--protected-metric",
                "invalid_format",
            ]
        )
    assert exc_info.value.code == 2


def test_adapter_comparison_loads_pretrained_adapter_and_cli_reports_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from service import evaluator
    from service.domain_adapter import DomainAdapter, train_collection_adapter

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "device", "cpu")
    _install_deterministic_color_embeddings(monkeypatch)

    # Save a pre-trained adapter file on disk that maps blue item toward red query (causing regression)
    candidate_adapter = DomainAdapter(dimension=512)
    blue_vec = _color_vector("blue")
    red_vec = _color_vector("red")
    train_collection_adapter(
        adapter=candidate_adapter,
        item_vectors=np.array([blue_vec]),
        target_vectors=np.array([red_vec]),
        epochs=20,
        lr=0.1,
    )
    adapter_file = tmp_path / "candidate_adapter.pt"
    candidate_adapter.save(adapter_file)

    pairs_file = tmp_path / "training-pairs.json"
    pairs_file.write_text(
        json.dumps(
            {
                "schema_version": "training-pairs-v1",
                "dataset_version": "smoke-pairs-v1",
                "training_pairs": [
                    {"pair_id": "pair-loaded-001", "item_id": "blue_fixture_001", "text": "red"}
                ],
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "artifacts" / "adapter-comparison.json"
    exit_code = evaluator.main(
        [
            "--manifest",
            "ci/fixtures/smoke-manifest.json",
            "--output",
            str(output_path),
            "--storage-dir",
            str(tmp_path / "storage"),
            "--adapter-path",
            str(adapter_file),
            "--training-pairs",
            str(pairs_file),
            "--protected-metric",
            "recall_at_1=0.0",
            "--model-version",
            "clip-cli-test",
            "--git-commit",
            "abc1234",
        ]
    )

    assert exit_code == 1
    assert output_path.exists()
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["adapter"]["source"] == "loaded"
    assert report["adapter"]["path"] == str(adapter_file)
    assert report["adapter"]["training_pairs_version"] == "smoke-pairs-v1"
    assert report["adapter"]["training_pair_ids"] == ["pair-loaded-001"]
    assert report["selection"]["status"] == "rejected"
    assert "metrics_comparison" in report
    assert report["base_model_frozen"] is True


def test_smoke_training_pairs_fixture_runs_via_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from service import evaluator

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "device", "cpu")
    _install_deterministic_color_embeddings(monkeypatch)

    output_path = tmp_path / "artifacts" / "smoke-adapter-comparison.json"
    exit_code = evaluator.main(
        [
            "--manifest",
            "ci/fixtures/smoke-manifest.json",
            "--training-pairs",
            "ci/fixtures/smoke-training-pairs.json",
            "--output",
            str(output_path),
            "--storage-dir",
            str(tmp_path / "storage"),
            "--epochs",
            "3",
            "--learning-rate",
            "0.01",
        ]
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["adapter"]["training_pairs_version"] == "smoke-pairs-v1"
    assert payload["adapter"]["training_pair_ids"] == [
        "smoke-pair-blue-001",
        "smoke-pair-red-001",
        "smoke-pair-green-001",
    ]
    assert payload["adapter"]["epochs"] == 3
    assert payload["adapter"]["learning_rate"] == 0.01
    assert payload["selection"]["status"] == "inconclusive"
    assert payload["base_model_frozen"] is True


def _color_vector(color: str) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    index = {"blue": 0, "red": 1, "green": 2}[color]
    vec[index] = 1.0
    return vec


def _install_deterministic_color_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_text_embedding(text: str):
        lowered = text.lower()
        for color in ("blue", "red", "green"):
            if color in lowered:
                return _color_vector(color)
        return np.zeros(512, dtype=np.float32)

    def fake_image_embedding(image):
        r, g, b = image.getpixel((0, 0))[:3]
        if b >= r and b >= g and b > 0:
            return _color_vector("blue")
        if r >= g and r >= b and r > 0:
            return _color_vector("red")
        if g >= r and g >= b and g > 0:
            return _color_vector("green")
        return np.zeros(512, dtype=np.float32)

    monkeypatch.setattr(engine, "get_text_embedding", fake_text_embedding)
    monkeypatch.setattr(engine, "get_embedding", fake_image_embedding)


def test_smoke_manifest_is_documented_as_smoke_gate_only():
    manifest = load_manifest(Path("ci/fixtures/smoke-manifest.json"))
    assert manifest["purpose"] == "smoke-gate-only"
    assert manifest["dataset_version"] == "smoke-v1"
    assert "not a production" in manifest["description"].lower()


def test_smoke_manifest_ranks_text_and_image_blue_red_green_first(tmp_path: Path):
    result = run_manifest_evaluation(
        manifest_path=Path("ci/fixtures/smoke-manifest.json"),
        storage_dir=tmp_path / "smoke",
        embedder=_DeterministicColorEmbedder(),
        model_version="clip-test-v1",
        git_commit="deadbeef",
    )

    by_id = {entry["query_id"]: entry for entry in result["queries"]}
    for color in ("blue", "red", "green"):
        expected_id = f"{color}_fixture_001"
        assert by_id[f"q_{color}_text_001"]["ranked_items"][0]["item_id"] == expected_id
        assert by_id[f"q_{color}_image_001"]["ranked_items"][0]["item_id"] == expected_id

    assert by_id["q_empty_filter_001"]["ranked_items"] == []
    assert by_id["q_empty_filter_001"]["outcome_correct"] is True
    assert result["metrics"]["recall_at_1_by_modality"] == {"text": 1.0, "image": 1.0}
    assert result["metrics"]["filter_correctness"] == 1.0
    assert result["metrics"]["test_pass_rate"] == 1.0


def test_smoke_manifest_evaluation_is_deterministic_across_runs(tmp_path: Path):
    embedder = _DeterministicColorEmbedder()
    manifest_path = Path("ci/fixtures/smoke-manifest.json")

    first = run_manifest_evaluation(
        manifest_path=manifest_path,
        storage_dir=tmp_path / "run1",
        embedder=embedder,
        model_version="clip-test-v1",
        git_commit="deadbeef",
    )
    second = run_manifest_evaluation(
        manifest_path=manifest_path,
        storage_dir=tmp_path / "run2",
        embedder=embedder,
        model_version="clip-test-v1",
        git_commit="deadbeef",
    )

    assert first == second
    assert first["collection_id"] == "fixture_catalog"
    assert first["model_version"] == "clip-test-v1"
    assert first["git_commit"] == "deadbeef"
    assert first["query_count"] == 7


def test_evaluator_flags_top_item_and_top_group_expected_outcome_mismatch(isolated_catalog):
    _, manager, embedder = isolated_catalog
    result = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "fixture_catalog",
            "queries": [
                {
                    "query_id": "q_wrong_top_item",
                    "modality": "text",
                    "query": "blue footwear",
                    "relevant_items": ["blue_fixture_001"],
                    "expected_outcome": {"top_item": "red_fixture_001"},
                },
                {
                    "query_id": "q_wrong_top_group",
                    "modality": "text",
                    "query": "blue footwear",
                    "relevant_items": ["blue_fixture_001"],
                    "expected_outcome": {"top_group": "red_product"},
                },
            ],
        },
        manager=manager,
        embedder=embedder,
    )

    assert result["queries"][0]["outcome_correct"] is False
    assert result["queries"][1]["outcome_correct"] is False
    assert result["metrics"]["outcome_correctness"] == 0.0
    assert result["metrics"]["test_pass_rate"] == 0.0


def test_evaluator_deduplicates_groups_when_group_by_enabled(tmp_path: Path):
    from core.collection_manager import CollectionManager

    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="grouped_catalog")

    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.9
    v2[1] = float(np.sqrt(1.0 - 0.9 ** 2))
    v3 = np.zeros(512, dtype=np.float32)
    v3[0] = 0.7
    v3[2] = float(np.sqrt(1.0 - 0.7 ** 2))

    collection.add_items(
        vectors=np.stack([v1, v2, v3]),
        item_ids=["blue_shoe_a", "blue_shoe_b", "red_shoe_a"],
        group_ids=["blue_product", "blue_product", "red_product"],
        metadatas=[
            {"category": "footwear"},
            {"category": "footwear"},
            {"category": "footwear"},
        ],
    )
    embedder = _VectorEmbedder(v1)

    grouped = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "grouped_catalog",
            "queries": [
                {
                    "query_id": "q_grouped",
                    "modality": "text",
                    "query": "footwear",
                    "relevant_items": ["blue_shoe_a"],
                    "relevant_groups": ["blue_product", "red_product"],
                    "filter": {"category": "footwear"},
                    "group_by": True,
                    "top_k": 2,
                }
            ],
        },
        manager=manager,
        embedder=embedder,
    )

    ungrouped = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "grouped_catalog",
            "queries": [
                {
                    "query_id": "q_ungrouped",
                    "modality": "text",
                    "query": "footwear",
                    "relevant_items": ["blue_shoe_a"],
                    "relevant_groups": ["blue_product", "red_product"],
                    "filter": {"category": "footwear"},
                    "group_by": False,
                    "top_k": 2,
                }
            ],
        },
        manager=manager,
        embedder=embedder,
    )

    assert [item["item_id"] for item in grouped["queries"][0]["ranked_items"]] == [
        "blue_shoe_a",
        "red_shoe_a",
    ]
    assert grouped["metrics"]["group_recall_at_5"] == 1.0
    assert [item["item_id"] for item in ungrouped["queries"][0]["ranked_items"]] == [
        "blue_shoe_a",
        "blue_shoe_b",
    ]
    assert ungrouped["metrics"]["group_recall_at_5"] == 0.5


def test_evaluator_respects_query_top_k_limit(tmp_path: Path):
    from core.collection_manager import CollectionManager

    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="topk_catalog")

    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.8
    v2[1] = 0.6
    v3 = np.zeros(512, dtype=np.float32)
    v3[1] = 1.0

    collection.add_items(
        vectors=np.stack([v1, v2, v3]),
        item_ids=["item_1", "item_2", "item_3"],
    )

    result = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "topk_catalog",
            "queries": [
                {
                    "query_id": "q_top_1",
                    "modality": "text",
                    "query": "first",
                    "relevant_items": ["item_1", "item_2"],
                    "top_k": 1,
                }
            ],
        },
        manager=manager,
        embedder=_VectorEmbedder(v1),
    )

    assert len(result["queries"][0]["ranked_items"]) == 1
    assert result["queries"][0]["recall_at_5"] == 0.5


def test_evaluator_computes_recall_at_k_and_mrr_for_non_top1_and_partial_matches(tmp_path: Path):
    from core.collection_manager import CollectionManager

    manager = CollectionManager(storage_dir=tmp_path, dimension=512)
    collection = manager.create_collection(collection_id="ranking_catalog")

    query_vec = np.zeros(512, dtype=np.float32)
    query_vec[0] = 1.0

    # Construct 6 unit vectors with strictly decreasing dot product with query_vec
    cosines = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    vectors = []
    for idx, cos_val in enumerate(cosines):
        vec = np.zeros(512, dtype=np.float32)
        vec[0] = cos_val
        if cos_val < 1.0:
            vec[idx] = float(np.sqrt(1.0 - cos_val ** 2))
        vectors.append(vec)

    collection.add_items(
        vectors=np.stack(vectors),
        item_ids=[f"item_{i}" for i in range(1, 7)],
        group_ids=[f"grp_{i}" for i in range(1, 7)],
    )

    result = evaluate_manifest(
        manifest={
            "dataset_version": "ranking-v1",
            "collection_id": "ranking_catalog",
            "queries": [
                {
                    "query_id": "q_rank_6",
                    "modality": "text",
                    "query": "sixth item",
                    "relevant_items": ["item_6"],
                    "relevant_groups": ["grp_6"],
                    "top_k": 10,
                },
                {
                    "query_id": "q_partial",
                    "modality": "text",
                    "query": "two items",
                    "relevant_items": ["item_2", "item_6"],
                    "relevant_groups": ["grp_2", "grp_6"],
                    "top_k": 5,
                },
            ],
        },
        manager=manager,
        embedder=_VectorEmbedder(query_vec),
    )

    rank_6_query = result["queries"][0]
    assert rank_6_query["recall_at_1"] == 0.0
    assert rank_6_query["recall_at_5"] == 0.0
    assert rank_6_query["recall_at_10"] == 1.0
    assert rank_6_query["mrr"] == pytest.approx(1.0 / 6.0)
    assert rank_6_query["group_recall_at_5"] == 0.0
    assert rank_6_query["group_recall_at_10"] == 1.0

    partial_query = result["queries"][1]
    assert partial_query["recall_at_1"] == 0.0
    assert partial_query["recall_at_5"] == 0.5
    assert partial_query["mrr"] == pytest.approx(0.5)
    assert partial_query["group_recall_at_5"] == 0.5


def test_evaluator_applies_operator_metadata_filters(isolated_catalog):
    _, manager, embedder = isolated_catalog
    result = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "fixture_catalog",
            "queries": [
                {
                    "query_id": "q_price_lte",
                    "modality": "text",
                    "query": "blue footwear",
                    "relevant_items": ["red_fixture_001"],
                    "filter": {"price": {"$lte": 100}},
                }
            ],
        },
        manager=manager,
        embedder=embedder,
    )

    assert [item["item_id"] for item in result["queries"][0]["ranked_items"]] == [
        "red_fixture_001",
        "green_fixture_001",
    ]
    assert result["metrics"]["filter_correctness"] == 1.0


def test_evaluator_flags_filter_violation_when_search_returns_unmatched_metadata():
    class _BrokenSearchCollection:
        def search(self, **kwargs):
            return [
                {
                    "item_id": "green_fixture_001",
                    "group_id": "green_product",
                    "similarity_score": 0.99,
                    "metadata": {"color": "green", "category": "accessory"},
                }
            ]

    class _StubManager:
        def get_collection(self, collection_id: str):
            return _BrokenSearchCollection()

    result = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "fixture_catalog",
            "queries": [
                {
                    "query_id": "q_filter_violation",
                    "modality": "text",
                    "query": "blue footwear",
                    "relevant_items": ["green_fixture_001"],
                    "filter": {"category": "footwear"},
                }
            ],
        },
        manager=_StubManager(),
        embedder=_DeterministicColorEmbedder(),
    )

    assert result["queries"][0]["filter_correct"] is False
    assert result["queries"][0]["passed"] is False
    assert result["metrics"]["filter_correctness"] == 0.0
    assert result["metrics"]["test_pass_rate"] == 0.0


def test_evaluator_fails_closed_on_unknown_filter_operator():
    class _StubCollection:
        def search(self, **kwargs):
            return [
                {
                    "item_id": "blue_fixture_001",
                    "group_id": "blue_product",
                    "similarity_score": 0.99,
                    "metadata": {"price": 120},
                }
            ]

    class _StubManager:
        def get_collection(self, collection_id: str):
            return _StubCollection()

    result = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "fixture_catalog",
            "queries": [
                {
                    "query_id": "q_unknown_op",
                    "modality": "text",
                    "query": "blue footwear",
                    "relevant_items": ["blue_fixture_001"],
                    "filter": {"price": {"$unsupported": 100}},
                }
            ],
        },
        manager=_StubManager(),
        embedder=_DeterministicColorEmbedder(),
    )

    assert result["queries"][0]["filter_correct"] is False
    assert result["metrics"]["filter_correctness"] == 0.0


def test_evaluator_scores_zero_recall_and_mrr_when_empty_expectation_returns_results(
    isolated_catalog,
):
    _, manager, embedder = isolated_catalog
    result = evaluate_manifest(
        manifest={
            "dataset_version": "smoke-v1",
            "collection_id": "fixture_catalog",
            "queries": [
                {
                    "query_id": "q_expected_empty_but_matched",
                    "modality": "text",
                    "query": "blue footwear",
                    "relevant_items": [],
                    "relevant_groups": [],
                    "filter": {"category": "footwear"},
                    "expected_outcome": {"empty": True},
                }
            ],
        },
        manager=manager,
        embedder=embedder,
    )

    query_record = result["queries"][0]
    assert query_record["outcome_correct"] is False
    assert query_record["recall_at_1"] == 0.0
    assert query_record["recall_at_5"] == 0.0
    assert query_record["recall_at_10"] == 0.0
    assert query_record["mrr"] == 0.0
    assert query_record["group_recall_at_1"] == 0.0


def test_evaluator_cli_writes_json_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from service import evaluator

    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    _install_deterministic_color_embeddings(monkeypatch)

    output_path = tmp_path / "artifacts" / "smoke-evaluation.json"
    exit_code = evaluator.main(
        [
            "--manifest",
            "ci/fixtures/smoke-manifest.json",
            "--output",
            str(output_path),
            "--storage-dir",
            str(tmp_path / "storage"),
            "--model-version",
            "clip-cli-test",
            "--git-commit",
            "abc1234",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["dataset_version"] == "smoke-v1"
    assert payload["collection_id"] == "fixture_catalog"
    assert payload["model_version"] == "clip-cli-test"
    assert payload["git_commit"] == "abc1234"
    assert payload["metrics"]["recall_at_1"] == 1.0
    assert payload["metrics"]["filter_correctness"] == 1.0

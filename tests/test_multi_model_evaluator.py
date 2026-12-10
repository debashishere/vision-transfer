from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core.collection_manager import CollectionManager, collection_manager
from core.engine import engine
from core.model_registry import (
    EmbeddingProvider,
    UnsupportedModalityError,
    model_registry,
    register_embedding_provider,
)
from service.evaluator import (
    compare_adapter_to_baseline,
    evaluate_manifest,
    run_adapter_comparison,
    run_benchmark_evaluation,
    run_manifest_evaluation,
)


class _FakeMultiDimProvider(EmbeddingProvider):
    """Deterministic EmbeddingProvider with configurable dimension and text support."""

    def __init__(
        self,
        model_id: str,
        dimension: int = 384,
        supports_text: bool = True,
        with_torch_model: bool = False,
    ):
        self.model_id = model_id
        self.dimension = dimension
        self.supports_text = supports_text
        self.trust_remote_code = False
        self._loaded = False
        self.model = None
        if with_torch_model:
            import torch

            self.model = torch.nn.Linear(4, 4)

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
        if not self.supports_text:
            return super().embed_text(text)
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
def isolated_registry_and_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _fail_global_init(*args, **kwargs):
        raise AssertionError("Global CLIP engine.initialize() should not be called for bound providers")

    monkeypatch.setattr(engine, "initialize", _fail_global_init)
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


def test_run_manifest_evaluation_resolves_bound_384d_provider_without_global_engine(
    isolated_registry_and_engine: Path,
):
    register_embedding_provider(
        _FakeMultiDimProvider("vendor/dual-384", dimension=384, supports_text=True)
    )

    red_img = isolated_registry_and_engine / "red.png"
    blue_img = isolated_registry_and_engine / "blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    manifest_path = isolated_registry_and_engine / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_version": "multi-384-v1",
                "collection_id": "catalog_384",
                "embedding_model_id": "vendor/dual-384",
                "items": [
                    {
                        "item_id": "item_red",
                        "image_path": str(red_img),
                        "group_id": "grp_red",
                        "metadata": {"color": "red"},
                    },
                    {
                        "item_id": "item_blue",
                        "image_path": str(blue_img),
                        "group_id": "grp_blue",
                        "metadata": {"color": "blue"},
                    },
                ],
                "queries": [
                    {
                        "query_id": "q_blue_txt",
                        "modality": "text",
                        "query": "blue sneaker",
                        "relevant_items": ["item_blue"],
                        "relevant_groups": ["grp_blue"],
                    },
                    {
                        "query_id": "q_red_img",
                        "modality": "image",
                        "image_path": str(red_img),
                        "relevant_items": ["item_red"],
                        "relevant_groups": ["grp_red"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    result = run_manifest_evaluation(manifest_path=manifest_path)

    assert result["model_version"] == "vendor/dual-384"
    assert result["embedding_model_id"] == "vendor/dual-384"
    assert result["dimension"] == 384
    assert result["supports_text"] is True
    assert result["metrics"]["recall_at_1"] == 1.0
    assert result["metrics"]["recall_at_1_by_modality"] == {"text": 1.0, "image": 1.0}


def test_evaluator_skips_or_validates_text_queries_for_image_only_provider(
    isolated_registry_and_engine: Path,
):
    register_embedding_provider(
        _FakeMultiDimProvider("facebook/dinov2-test", dimension=384, supports_text=False)
    )

    red_img = isolated_registry_and_engine / "red.png"
    blue_img = isolated_registry_and_engine / "blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    manifest_payload = {
        "dataset_version": "image-only-v1",
        "collection_id": "catalog_dino",
        "embedding_model_id": "facebook/dinov2-test",
        "items": [
            {"item_id": "item_red", "image_path": str(red_img), "group_id": "grp_red"},
            {"item_id": "item_blue", "image_path": str(blue_img), "group_id": "grp_blue"},
        ],
        "queries": [
            {
                "query_id": "q_blue_txt",
                "modality": "text",
                "query": "blue sneaker",
                "relevant_items": ["item_blue"],
                "relevant_groups": ["grp_blue"],
            },
            {
                "query_id": "q_red_img",
                "modality": "image",
                "image_path": str(red_img),
                "relevant_items": ["item_red"],
                "relevant_groups": ["grp_red"],
            },
        ],
    }
    manifest_path = isolated_registry_and_engine / "dino_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    # Default: skips text queries when supports_text=False and evaluates image queries
    result = run_manifest_evaluation(manifest_path=manifest_path)
    assert result["embedding_model_id"] == "facebook/dinov2-test"
    assert result["dimension"] == 384
    assert result["supports_text"] is False
    assert result["query_count"] == 1
    assert result["skipped_query_count"] == 1
    assert result["skipped_queries"] == [
        {
            "query_id": "q_blue_txt",
            "modality": "text",
            "reason": "unsupported_modality",
        }
    ]
    assert result["metrics"]["recall_at_1"] == 1.0
    assert result["metrics"]["recall_at_1_by_modality"] == {"image": 1.0}

    # Strict modality validation: raises UnsupportedModalityError on text queries
    manager = CollectionManager(storage_dir=isolated_registry_and_engine / "strict_store")
    coll = manager.create_collection("catalog_dino_strict", embedding_model_id="facebook/dinov2-test")
    provider = model_registry.get_embedding_provider("facebook/dinov2-test")
    coll.add_items(
        vectors=np.stack([provider.embed_image(Image.open(red_img)), provider.embed_image(Image.open(blue_img))]),
        item_ids=["item_red", "item_blue"],
    )
    with pytest.raises(UnsupportedModalityError):
        evaluate_manifest(
            manifest={**manifest_payload, "collection_id": "catalog_dino_strict"},
            manager=manager,
            validate_modalities=True,
        )


def test_run_benchmark_evaluation_resolves_bound_image_only_provider(
    isolated_registry_and_engine: Path,
):
    from service.benchmark import compute_labels_digest

    register_embedding_provider(
        _FakeMultiDimProvider("facebook/dinov2-bench", dimension=384, supports_text=False)
    )
    red_img = isolated_registry_and_engine / "bench_red.png"
    blue_img = isolated_registry_and_engine / "bench_blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    benchmark_payload = {
        "schema_version": "benchmark-v1",
        "dataset_version": "bench-dino-v1",
        "collection_id": "bench_dino_coll",
        "embedding_model_id": "facebook/dinov2-bench",
        "owner": "search-quality",
        "access": {
            "classification": "public",
            "ci_safe": True,
            "pii_present": False,
            "allowed_roles": ["ci-runner"],
            "redacted_fields": ["owner", "access"],
        },
        "annotation": {
            "provenance": "expert-review",
            "annotator_count": 2,
            "disagreement_rate": 0.0,
        },
        "items": [
            {
                "item_id": "item_train_1",
                "group_id": "grp_train",
                "split": "train",
                "captured_at": "2026-01-01",
                "image_path": str(red_img),
            },
            {
                "item_id": "item_test_blue",
                "group_id": "grp_test_blue",
                "split": "test",
                "captured_at": "2026-02-01",
                "image_path": str(blue_img),
            },
        ],
        "queries": [
            {
                "query_id": "q_bench_txt",
                "split": "test",
                "modality": "text",
                "query": "blue item",
                "relevant_items": ["item_test_blue"],
                "relevant_groups": ["grp_test_blue"],
            },
            {
                "query_id": "q_bench_img",
                "split": "test",
                "modality": "image",
                "image_path": str(blue_img),
                "relevant_items": ["item_test_blue"],
                "relevant_groups": ["grp_test_blue"],
            },
        ],
    }
    benchmark_payload["labels_digest"] = compute_labels_digest(benchmark_payload, split="test")
    bench_path = isolated_registry_and_engine / "benchmark.json"
    bench_path.write_text(json.dumps(benchmark_payload), encoding="utf-8")

    result = run_benchmark_evaluation(
        benchmark_path=bench_path,
        split="test",
    )
    assert result["embedding_model_id"] == "facebook/dinov2-bench"
    assert result["dimension"] == 384
    assert result["supports_text"] is False
    assert result["query_count"] == 1
    assert result["skipped_query_count"] == 1
    assert result["metrics"]["recall_at_1_by_modality"] == {"image": 1.0}


def test_run_adapter_comparison_persists_384d_adapter_and_verifies_bound_provider_frozen(
    isolated_registry_and_engine: Path,
):
    import torch

    provider = _FakeMultiDimProvider(
        "vendor/dual-384-trainable",
        dimension=384,
        supports_text=True,
        with_torch_model=True,
    )
    register_embedding_provider(provider)
    before_weights = [p.detach().clone() for p in provider.model.parameters()]

    red_img = isolated_registry_and_engine / "red.png"
    blue_img = isolated_registry_and_engine / "blue.png"
    # Mixed-reddish image initially closer to red, which we adapt toward "blue"
    mix_img = isolated_registry_and_engine / "mix.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)
    Image.new("RGB", (16, 16), color=(180, 0, 80)).save(mix_img)

    manifest_path = isolated_registry_and_engine / "adapter_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_version": "adapter-384-v1",
                "collection_id": "adapter_384_coll",
                "embedding_model_id": "vendor/dual-384-trainable",
                "items": [
                    {"item_id": "item_red", "image_path": str(red_img)},
                    {"item_id": "item_blue", "image_path": str(blue_img)},
                ],
                "queries": [
                    {
                        "query_id": "q_red_to_blue",
                        "modality": "text",
                        "query": "red item",
                        "relevant_items": ["item_blue"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    storage_dir = isolated_registry_and_engine / "adapter_store"
    result = run_adapter_comparison(
        manifest_path=manifest_path,
        training_pairs=[{"pair_id": "tp-1", "item_id": "item_red", "text": "blue"}],
        storage_dir=storage_dir,
        epochs=30,
        learning_rate=0.1,
    )

    assert result["embedding_model_id"] == "vendor/dual-384-trainable"
    assert result["dimension"] == 384
    assert result["model_version"] == "vendor/dual-384-trainable"
    assert result["base_model_frozen"] is True
    assert result["selection"]["status"] == "approved"
    assert result["adapter"]["persisted"] is True
    assert all(not p.requires_grad for p in provider.model.parameters())
    assert all(torch.equal(b, c) for b, c in zip(before_weights, provider.model.parameters()))

    rehydrated = CollectionManager(storage_dir=storage_dir)
    assert rehydrated.rehydrate_all() == 1
    coll = rehydrated.get_collection("adapter_384_coll")
    assert coll is not None and coll.has_adapter and coll.adapter.dimension == 384


def test_adapter_comparison_validates_text_training_and_supports_pretrained_adapter_on_image_only_collection(
    isolated_registry_and_engine: Path,
):
    from service.domain_adapter import DomainAdapter

    provider = _FakeMultiDimProvider(
        "facebook/dinov2-adapter-test",
        dimension=384,
        supports_text=False,
        with_torch_model=True,
    )
    register_embedding_provider(provider)

    red_img = isolated_registry_and_engine / "dino_red.png"
    blue_img = isolated_registry_and_engine / "dino_blue.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(red_img)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(blue_img)

    manager = CollectionManager(storage_dir=isolated_registry_and_engine / "dino_store")
    coll = manager.create_collection("dino_adapter_coll", embedding_model_id="facebook/dinov2-adapter-test")
    loaded_provider = model_registry.get_embedding_provider("facebook/dinov2-adapter-test")
    coll.add_items(
        vectors=np.stack(
            [
                loaded_provider.embed_image(Image.open(red_img)),
                loaded_provider.embed_image(Image.open(blue_img)),
            ]
        ),
        item_ids=["item_red", "item_blue"],
    )

    manifest = {
        "dataset_version": "dino-adapter-v1",
        "collection_id": "dino_adapter_coll",
        "queries": [
            {
                "query_id": "q_txt_skip",
                "modality": "text",
                "query": "blue",
                "relevant_items": ["item_blue"],
            },
            {
                "query_id": "q_img_red_to_blue",
                "modality": "image",
                "image_path": str(red_img),
                "relevant_items": ["item_blue"],
            },
        ],
    }

    # 1. Text-pair training against image-only collection raises UnsupportedModalityError
    with pytest.raises(UnsupportedModalityError, match="does not support text"):
        compare_adapter_to_baseline(
            manifest=manifest,
            training_pairs=[{"pair_id": "tp-1", "item_id": "item_red", "text": "blue"}],
            manager=manager,
        )

    # 2. Pre-trained 384-d adapter evaluation (train_adapter=False) skips text queries & evaluates image queries
    pretrained = DomainAdapter(dimension=384)
    with pytest.MonkeyPatch.context():
        import torch

        with torch.no_grad():
            # Map red [1, 0, 0, ...] -> blue [0, 0, 1, ...]
            pretrained.fc.weight.zero_()
            pretrained.fc.weight[2, 0] = 1.0
    adapter_file = isolated_registry_and_engine / "pretrained_384.pt"
    pretrained.save(adapter_file)

    result = compare_adapter_to_baseline(
        manifest=manifest,
        adapter_path=adapter_file,
        train_adapter=False,
        manager=manager,
    )
    assert result["embedding_model_id"] == "facebook/dinov2-adapter-test"
    assert result["dimension"] == 384
    assert result["supports_text"] is False
    assert result["base_model_frozen"] is True
    assert result["baseline"]["skipped_query_count"] == 1
    assert result["adapted"]["skipped_query_count"] == 1
    assert "text_recall_at_1" not in result["selection"]["protected_metrics"]
    assert result["selection"]["status"] == "approved"
    assert coll.has_adapter and coll.adapter.dimension == 384

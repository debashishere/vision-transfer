import pytest
from pathlib import Path
from core.collection_manager import CollectionManager


def test_create_collection_initializes_isolated_storage_and_index(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path)

    collection = manager.create_collection(
        collection_id="apparel_v1",
        description="Footwear and accessories",
        metadata={"tenant_id": "tenant_42"},
    )

    assert collection.collection_id == "apparel_v1"
    assert collection.total_items == 0

    coll_dir = tmp_path / "collections" / "apparel_v1"
    assert coll_dir.is_dir()
    assert (coll_dir / "index.faiss").is_file()
    assert (coll_dir / "metadata.db").is_file()
    assert (coll_dir / "config.json").is_file()


def test_create_duplicate_collection_raises_error(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path)
    manager.create_collection(collection_id="apparel_v1")

    with pytest.raises(ValueError, match="already exists"):
        manager.create_collection(collection_id="apparel_v1")


def test_snapshot_durability_and_rehydration_across_restart(tmp_path: Path):
    import numpy as np

    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    coll = manager.create_collection(
        collection_id="catalog_a",
        description="Catalog A",
        metadata={"category": "electronics"},
    )

    # Add 2 dummy 4-dimensional vectors
    vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype="float32")
    item_ids = ["item_1", "item_2"]
    group_ids = ["grp_x", "grp_x"]
    metadatas = [{"name": "Item 1"}, {"name": "Item 2"}]

    count = coll.add_items(vectors=vectors, item_ids=item_ids, group_ids=group_ids, metadatas=metadatas)
    assert count == 2
    assert coll.total_items == 2

    # Snapshot to disk
    coll.save_snapshot()
    coll.close()

    # Simulate service restart with a fresh manager pointing to same storage
    fresh_manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    rehydrated_count = fresh_manager.rehydrate_all()

    assert rehydrated_count == 1
    rehydrated_coll = fresh_manager.get_collection("catalog_a")
    assert rehydrated_coll is not None
    assert rehydrated_coll.total_items == 2
    assert rehydrated_coll.collection_id == "catalog_a"


def test_list_collections_reports_metadata_and_counts(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    manager.create_collection(
        collection_id="coll_1",
        description="First collection",
    )
    manager.create_collection(
        collection_id="coll_2",
        description="Second collection",
    )

    summaries = manager.list_collections()
    assert len(summaries) == 2
    summary_map = {s["collection_id"]: s for s in summaries}
    assert "coll_1" in summary_map
    assert "coll_2" in summary_map
    assert summary_map["coll_1"]["description"] == "First collection"
    assert summary_map["coll_1"]["total_items"] == 0
    assert summary_map["coll_1"]["persisted"] is True


def test_delete_collection_purges_memory_and_disk(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    manager.create_collection(
        collection_id="coll_to_delete",
        description="To be purged",
    )

    coll_dir = tmp_path / "collections" / "coll_to_delete"
    assert coll_dir.is_dir()
    assert manager.get_collection("coll_to_delete") is not None

    deleted = manager.delete_collection("coll_to_delete")
    assert deleted is True

    # Memory state cleaned
    assert manager.get_collection("coll_to_delete") is None
    # Disk assets purged
    assert not coll_dir.exists()


def test_delete_nonexistent_collection_returns_false(tmp_path: Path):
    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    deleted = manager.delete_collection("nonexistent_id")
    assert deleted is False


def test_collection_store_persists_and_rehydrates_embedding_model_and_dimension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import json
    from collections import OrderedDict
    import numpy as np
    from core.model_registry import EmbeddingProvider, model_registry, register_embedding_provider

    class _Provider384(EmbeddingProvider):
        model_id = "vendor/embed-384"
        dimension = 384
        supports_text = False
        trust_remote_code = False

        @property
        def is_loaded(self) -> bool:
            return False

        def load(self) -> None:
            pass

        def unload(self) -> None:
            pass

        def embed_image(self, image) -> np.ndarray:
            return np.zeros(384, dtype=np.float32)

    monkeypatch.setattr(model_registry, "_providers", dict(model_registry._providers))
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict(model_registry._loaded_lru))
    register_embedding_provider(_Provider384())

    manager = CollectionManager(storage_dir=tmp_path)
    coll = manager.create_collection(
        collection_id="persisted_384",
        embedding_model_id="vendor/embed-384",
    )
    assert coll.embedding_model_id == "vendor/embed-384"
    assert coll.dimension == 384

    cfg = json.loads((tmp_path / "collections" / "persisted_384" / "config.json").read_text())
    assert cfg["embedding_model_id"] == "vendor/embed-384"
    assert cfg["dimension"] == 384
    coll.close()

    fresh_manager = CollectionManager(storage_dir=tmp_path)
    assert fresh_manager.rehydrate_all() == 1
    rehydrated = fresh_manager.get_collection("persisted_384")
    assert rehydrated is not None
    assert rehydrated.embedding_model_id == "vendor/embed-384"
    assert rehydrated.dimension == 384
    summaries = {s["collection_id"]: s for s in fresh_manager.list_collections()}
    assert summaries["persisted_384"]["embedding_model_id"] == "vendor/embed-384"
    assert summaries["persisted_384"]["dimension"] == 384


def test_legacy_collections_without_model_config_default_to_clip_512(tmp_path: Path):
    import json
    import faiss
    import numpy as np
    import sqlite3

    # 1. Legacy collection with config.json lacking embedding_model_id and dimension
    legacy_with_cfg = tmp_path / "collections" / "legacy_cfg"
    legacy_with_cfg.mkdir(parents=True)
    (legacy_with_cfg / "config.json").write_text(
        json.dumps({"collection_id": "legacy_cfg", "description": "Old catalog", "metadata": {}})
    )
    idx1 = faiss.IndexFlatIP(512)
    vec = np.zeros((1, 512), dtype=np.float32)
    vec[0, 0] = 1.0
    idx1.add(vec)
    faiss.write_index(idx1, str(legacy_with_cfg / "index.faiss"))

    # 2. Legacy collection with null model config fields
    legacy_null_cfg = tmp_path / "collections" / "legacy_null"
    legacy_null_cfg.mkdir(parents=True)
    (legacy_null_cfg / "config.json").write_text(
        json.dumps({"collection_id": "legacy_null", "embedding_model_id": None, "dimension": None})
    )
    faiss.write_index(faiss.IndexFlatIP(512), str(legacy_null_cfg / "index.faiss"))

    # 3. Legacy collection with no config.json at all
    legacy_no_cfg = tmp_path / "collections" / "legacy_no_cfg"
    legacy_no_cfg.mkdir(parents=True)
    faiss.write_index(faiss.IndexFlatIP(512), str(legacy_no_cfg / "index.faiss"))

    manager = CollectionManager(storage_dir=tmp_path)
    assert manager.rehydrate_all() == 3

    summaries = {s["collection_id"]: s for s in manager.list_collections()}
    for cid in ("legacy_cfg", "legacy_null", "legacy_no_cfg"):
        coll = manager.get_collection(cid)
        assert coll is not None
        assert coll.embedding_model_id == "openai/clip-vit-base-patch32"
        assert coll.dimension == 512
        assert summaries[cid]["embedding_model_id"] == "openai/clip-vit-base-patch32"
        assert summaries[cid]["dimension"] == 512

    assert manager.get_collection("legacy_cfg").total_items == 1



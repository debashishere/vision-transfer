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



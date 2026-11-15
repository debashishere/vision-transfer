import numpy as np
import pytest
from core.collection_manager import CollectionManager


def test_group_rollup_returns_top_k_groups_even_with_many_duplicates(tmp_path):
    """When one group dominates the index, group_by=True must still return top_k unique groups."""
    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    coll = manager.create_collection("overfetch_coll")

    # 30 items in group_A (dominant), 1 item in group_B, 1 item in group_C
    vectors = []
    item_ids = []
    group_ids = []
    for i in range(30):
        v = np.array([0.9 - i * 0.01, 0.1, 0.0, 0.0], dtype=np.float32)
        vectors.append(v)
        item_ids.append(f"item_a_{i}")
        group_ids.append("group_A")

    v_b = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float32)
    vectors.append(v_b)
    item_ids.append("item_b")
    group_ids.append("group_B")

    v_c = np.array([0.4, 0.4, 0.4, 0.0], dtype=np.float32)
    vectors.append(v_c)
    item_ids.append("item_c")
    group_ids.append("group_C")

    coll.add_items(
        vectors=np.stack(vectors),
        item_ids=item_ids,
        group_ids=group_ids,
    )

    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = coll.search(query_vector=query, top_k=3, group_by=True)

    # Must return 3 unique groups, not just 1 or 2
    returned_groups = [r["group_id"] for r in results]
    assert len(returned_groups) == 3
    assert len(set(returned_groups)) == 3


def test_restrictive_filter_returns_all_matching_items(tmp_path):
    """When a filter is very restrictive, search must still find all matching items."""
    manager = CollectionManager(storage_dir=tmp_path, dimension=4)
    coll = manager.create_collection("filter_deep_coll")

    vectors = []
    item_ids = []
    metadatas = []
    # 25 items with category=shoes, 3 items with category=hats (deep in the index)
    for i in range(25):
        v = np.array([0.99 - i * 0.01, 0.1, 0.0, 0.0], dtype=np.float32)
        vectors.append(v)
        item_ids.append(f"shoe_{i}")
        metadatas.append({"category": "shoes"})

    for i in range(3):
        v = np.array([0.5 - i * 0.1, 0.3, 0.2, 0.0], dtype=np.float32)
        vectors.append(v)
        item_ids.append(f"hat_{i}")
        metadatas.append({"category": "hats"})

    coll.add_items(
        vectors=np.stack(vectors),
        item_ids=item_ids,
        metadatas=metadatas,
    )

    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = coll.search(query_vector=query, top_k=3, filter_dict={"category": "hats"})

    # Must find all 3 hat items even though they're deep in the index
    assert len(results) == 3
    assert all(r["metadata"]["category"] == "hats" for r in results)

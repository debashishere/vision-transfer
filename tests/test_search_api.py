import pytest
from pathlib import Path
from starlette.testclient import TestClient

from main import app
from core.collection_manager import collection_manager
from core.engine import engine


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)
    with TestClient(app) as test_client:
        yield test_client


def test_search_nonexistent_collection_returns_404(client: TestClient):
    response = client.post("/collections/nonexistent_coll/search", json={"query_text": "shoes"})
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_search_empty_collection_returns_empty_results(client: TestClient):
    client.post("/collections", json={"collection_id": "empty_catalog"})
    
    response = client.post("/collections/empty_catalog/search", json={"query_text": "minimalist sneakers"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["collection_id"] == "empty_catalog"
    assert data["query_modality"] == "text"
    assert data["total_results"] == 0
    assert data["results"] == []


def test_text_search_retrieves_ranked_neighbors(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import numpy as np

    client.post("/collections", json={"collection_id": "test_catalog"})
    coll = collection_manager.get_collection("test_catalog")
    assert coll is not None

    # Setup vectors: 3 items in 512-dim space
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0  # similarity = 1.0 with query [1, 0, ...]
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.6
    v2[1] = 0.8  # similarity = 0.6 with query [1, 0, ...]
    v3 = np.zeros(512, dtype=np.float32)
    v3[1] = 1.0  # similarity = 0.0 with query [1, 0, ...]

    coll.add_items(
        vectors=np.stack([v1, v2, v3]),
        item_ids=["sku_red_shoe", "sku_blue_shoe", "sku_hat"],
        group_ids=["grp_shoes", "grp_shoes", "grp_accessories"],
        metadatas=[
            {"title": "Red Running Shoe", "category": "footwear"},
            {"title": "Blue Running Shoe", "category": "footwear"},
            {"title": "Wool Hat", "category": "apparel"},
        ],
    )

    query_vec = np.zeros(512, dtype=np.float32)
    query_vec[0] = 1.0

    monkeypatch.setattr(engine, "get_text_embedding", lambda text: query_vec)

    res = client.post(
        "/collections/test_catalog/search",
        json={"query_text": "running shoe", "top_k": 2},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["collection_id"] == "test_catalog"
    assert data["query_modality"] == "text"
    assert data["total_results"] == 2
    assert len(data["results"]) == 2

    # Verify rank order and item structure
    assert data["results"][0]["item_id"] == "sku_red_shoe"
    assert data["results"][0]["group_id"] == "grp_shoes"
    assert pytest.approx(data["results"][0]["similarity_score"], rel=1e-3) == 1.0
    assert data["results"][0]["metadata"]["category"] == "footwear"

    assert data["results"][1]["item_id"] == "sku_blue_shoe"
    assert data["results"][1]["group_id"] == "grp_shoes"
    assert pytest.approx(data["results"][1]["similarity_score"], rel=1e-3) == 0.6


def test_image_search_retrieves_ranked_neighbors(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import io
    import numpy as np
    from PIL import Image

    client.post("/collections", json={"collection_id": "image_catalog"})
    coll = collection_manager.get_collection("image_catalog")
    assert coll is not None

    v1 = np.zeros(512, dtype=np.float32)
    v1[2] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[2] = 0.7
    v2[3] = 0.714

    coll.add_items(
        vectors=np.stack([v1, v2]),
        item_ids=["item_art_1", "item_art_2"],
        group_ids=["artist_picasso", "artist_monet"],
        metadatas=[{"style": "cubism"}, {"style": "impressionism"}],
    )

    query_vec = np.zeros(512, dtype=np.float32)
    query_vec[2] = 1.0

    monkeypatch.setattr(engine, "get_embedding", lambda img: query_vec)

    # Create dummy PNG image in-memory
    img_bytes = io.BytesIO()
    Image.new("RGB", (32, 32), color="red").save(img_bytes, format="PNG")
    img_bytes.seek(0)

    res = client.post(
        "/collections/image_catalog/search",
        files={"file": ("query.png", img_bytes.getvalue(), "image/png")},
        data={"top_k": "1"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["collection_id"] == "image_catalog"
    assert data["query_modality"] == "image"
    assert data["total_results"] == 1
    assert data["results"][0]["item_id"] == "item_art_1"
    assert data["results"][0]["group_id"] == "artist_picasso"
    assert pytest.approx(data["results"][0]["similarity_score"], rel=1e-3) == 1.0


def test_image_search_invalid_file_returns_400(client: TestClient):
    client.post("/collections", json={"collection_id": "image_catalog_bad"})
    coll = collection_manager.get_collection("image_catalog_bad")
    assert coll is not None

    import numpy as np
    coll.add_items(
        vectors=np.ones((1, 512), dtype=np.float32),
        item_ids=["item_1"],
    )

    res = client.post(
        "/collections/image_catalog_bad/search",
        files={"file": ("query.txt", b"not a real image", "text/plain")},
    )
    assert res.status_code == 400
    assert "invalid image" in res.json()["detail"].lower()


def test_search_group_rollup_deduplication(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import numpy as np

    client.post("/collections", json={"collection_id": "group_catalog"})
    coll = collection_manager.get_collection("group_catalog")
    assert coll is not None

    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 0.95
    v1[1] = 0.3122
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.90
    v2[1] = 0.4358
    v3 = np.zeros(512, dtype=np.float32)
    v3[0] = 0.85
    v3[1] = 0.5267
    v4 = np.zeros(512, dtype=np.float32)
    v4[0] = 0.70
    v4[1] = 0.7141

    coll.add_items(
        vectors=np.stack([v1, v2, v3, v4]),
        item_ids=["variant_red", "variant_blue", "variant_green", "boot_black"],
        group_ids=["prod_shoe", "prod_shoe", "prod_shoe", "prod_boot"],
        metadatas=[
            {"color": "red"},
            {"color": "blue"},
            {"color": "green"},
            {"color": "black"},
        ],
    )

    query_vec = np.zeros(512, dtype=np.float32)
    query_vec[0] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: query_vec)

    # 1. Without group_by (group_by=False)
    res_nogroup = client.post(
        "/collections/group_catalog/search",
        json={"query_text": "shoes", "top_k": 2, "group_by": False},
    )
    assert res_nogroup.status_code == 200
    items_nogroup = [r["item_id"] for r in res_nogroup.json()["results"]]
    assert items_nogroup == ["variant_red", "variant_blue"]

    # 2. With group_by=True: should collapse 'prod_shoe' to 'variant_red' and include 'boot_black'
    res_group = client.post(
        "/collections/group_catalog/search",
        json={"query_text": "shoes", "top_k": 2, "group_by": True},
    )
    assert res_group.status_code == 200
    data_group = res_group.json()
    assert data_group["total_results"] == 2
    assert [r["item_id"] for r in data_group["results"]] == ["variant_red", "boot_black"]
    assert [r["group_id"] for r in data_group["results"]] == ["prod_shoe", "prod_boot"]


def test_search_metadata_filtering(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import numpy as np

    client.post("/collections", json={"collection_id": "filter_catalog"})
    coll = collection_manager.get_collection("filter_catalog")
    assert coll is not None

    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 0.99
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.95
    v3 = np.zeros(512, dtype=np.float32)
    v3[0] = 0.90
    v4 = np.zeros(512, dtype=np.float32)
    v4[0] = 0.85

    coll.add_items(
        vectors=np.stack([v1, v2, v3, v4]),
        item_ids=["boot_expensive", "boot_cheap", "jacket_outer", "boot_discontinued"],
        group_ids=["grp_1", "grp_2", "grp_3", "grp_4"],
        metadatas=[
            {"category": "footwear", "price": 250.0, "status": "active"},
            {"category": "footwear", "price": 95.0, "status": "active"},
            {"category": "outerwear", "price": 90.0, "status": "active"},
            {"category": "footwear", "price": 80.0, "status": "discontinued"},
        ],
    )

    query_vec = np.zeros(512, dtype=np.float32)
    query_vec[0] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: query_vec)

    # 1. Category exact match filter
    res = client.post(
        "/collections/filter_catalog/search",
        json={"query_text": "boots", "filter": {"category": "footwear"}},
    )
    assert res.status_code == 200
    ids = [r["item_id"] for r in res.json()["results"]]
    assert "jacket_outer" not in ids
    assert ids == ["boot_expensive", "boot_cheap", "boot_discontinued"]

    # 2. Composite filter with price threshold ($lte) and status check
    res_composite = client.post(
        "/collections/filter_catalog/search",
        json={
            "query_text": "boots",
            "filter": {
                "category": "footwear",
                "price": {"$lte": 100.0},
                "status": "active",
            },
        },
    )
    assert res_composite.status_code == 200
    comp_results = res_composite.json()["results"]
    assert len(comp_results) == 1
    assert comp_results[0]["item_id"] == "boot_cheap"
    assert comp_results[0]["metadata"]["price"] == 95.0


def test_search_image_with_form_filter_and_grouping(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import io
    import numpy as np
    from PIL import Image

    client.post("/collections", json={"collection_id": "multipart_combo_catalog"})
    coll = collection_manager.get_collection("multipart_combo_catalog")
    assert coll is not None

    v1 = np.zeros(512, dtype=np.float32); v1[0] = 0.99
    v2 = np.zeros(512, dtype=np.float32); v2[0] = 0.95
    v3 = np.zeros(512, dtype=np.float32); v3[0] = 0.90

    coll.add_items(
        vectors=np.stack([v1, v2, v3]),
        item_ids=["shoe_red_variant", "shoe_blue_variant", "bag_leather"],
        group_ids=["grp_shoe", "grp_shoe", "grp_bag"],
        metadatas=[
            {"category": "footwear"},
            {"category": "footwear"},
            {"category": "accessories"},
        ],
    )

    query_vec = np.zeros(512, dtype=np.float32); query_vec[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda img: query_vec)

    img_bytes = io.BytesIO()
    Image.new("RGB", (16, 16), color="blue").save(img_bytes, format="PNG")

    res = client.post(
        "/collections/multipart_combo_catalog/search",
        files={"file": ("query.png", img_bytes.getvalue(), "image/png")},
        data={"top_k": "5", "group_by": "true", "filter": '{"category": "footwear"}'},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["query_modality"] == "image"
    assert data["total_results"] == 1
    assert data["results"][0]["item_id"] == "shoe_red_variant"
    assert data["results"][0]["group_id"] == "grp_shoe"

import numpy as np
from pathlib import Path
from PIL import Image
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from main import app


def test_collection_item_ingestion_accepts_local_images_and_reports_failures(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    image_path = tmp_path / "blue.png"
    Image.new("RGB", (32, 32), color="blue").save(image_path)
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda image: vector)

    with TestClient(app) as client:
        create_response = client.post(
            "/collections",
            json={"collection_id": "ingestion_catalog"},
        )
        assert create_response.status_code == 201

        response = client.post(
            "/collections/ingestion_catalog/items",
            json={
                "items": [
                    {
                        "item_id": "shoe_blue_001",
                        "image_path": str(image_path),
                        "group_id": "shoe_blue",
                        "metadata": {"category": "footwear", "price": 120},
                    },
                    {
                        "item_id": "broken_item",
                        "image_path": str(tmp_path / "missing.png"),
                    },
                ]
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["ingested_count"] == 1
    assert data["total_items"] == 1
    assert data["failed_items"][0]["item_id"] == "broken_item"

import base64
from collections import OrderedDict
import io
from pathlib import Path
import httpx
import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient

from core.collection_manager import collection_manager
from core.engine import engine
from core.model_registry import EmbeddingProvider, model_registry
from core.url_fetcher import (
    parse_links_input,
    sanitize_url_for_metadata,
    unwrap_image_url,
)
from main import app


class _DummyProvider(EmbeddingProvider):
    def __init__(self):
        self.model_id = "openai/clip-vit-base-patch32"
        self.dimension = 512
        self.supports_text = True
        self.trust_remote_code = False

    @property
    def is_loaded(self) -> bool:
        return True

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def embed_image(self, image) -> np.ndarray:
        arr = np.asarray(image.resize((4, 4)), dtype=np.float32).mean(axis=(0, 1))
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[:3] = arr / (np.linalg.norm(arr) + 1e-8)
        return vec

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = 1.0
        return vec


def _png_bytes(rgb=(220, 40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_url_unwrapping_and_link_parsing():
    target, meta = unwrap_image_url(
        "https://www.google.com/imgres?imgurl=https%3A%2F%2Fcdn.shop.com%2Fsneaker.jpg&imgrefurl=https%3A%2F%2Fshop.com%2Fp%2F1"
    )
    assert target == "https://cdn.shop.com/sneaker.jpg"
    assert meta["source_page_url"] == "https://shop.com/p/1"

    target_gurl, _ = unwrap_image_url("https://www.google.com/url?q=https%3A%2F%2Fimg.site%2Fpic.png")
    assert target_gurl == "https://img.site/pic.png"

    assert (
        sanitize_url_for_metadata("https://cdn.example.com/a.jpg?w=800&token=secret123&api_key=abc")
        == "https://cdn.example.com/a.jpg?w=800"
    )

    b64 = base64.b64encode(_png_bytes()).decode("ascii")
    data_uri = f"data:image/png;base64,{b64}"
    parsed = parse_links_input(f"{data_uri}\nhttps://a.com/1.jpg, https://b.com/2.png\nhttps://a.com/1.jpg")
    assert len(parsed) == 3
    assert parsed[0] == data_uri
    assert parsed[1] == "https://a.com/1.jpg"
    assert parsed[2] == "https://b.com/2.png"


def test_ingest_from_links_and_search_by_image_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    monkeypatch.setattr(model_registry, "_providers", {"openai/clip-vit-base-patch32": _DummyProvider()})
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict())
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    red_bytes = _png_bytes((230, 20, 20))
    blue_bytes = _png_bytes((20, 20, 230))
    green_bytes = _png_bytes((20, 220, 20))

    async def mock_get(self, url, **kwargs):
        url_str = str(url)
        req = httpx.Request("GET", url_str)
        if url_str == "https://cdn.example.com/red-shoe.png":
            return httpx.Response(200, content=red_bytes, headers={"content-type": "image/png"}, request=req)
        if url_str == "https://cdn.example.com/google-target.png":
            return httpx.Response(200, content=blue_bytes, headers={"content-type": "image/png"}, request=req)
        if url_str == "https://shop.example.com/product/green-mug":
            html = (
                "<html><head><title>Emerald Mug | Shop</title>"
                '<meta property="og:image" content="/assets/mug.png" /></head></html>'
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html; charset=utf-8"}, request=req)
        if url_str == "https://shop.example.com/assets/mug.png":
            return httpx.Response(200, content=green_bytes, headers={"content-type": "image/png"}, request=req)
        return httpx.Response(404, text="Not found", request=req)

    monkeypatch.setattr(httpx.AsyncClient, "get", mock_get)

    b64_data = base64.b64encode(_png_bytes((240, 200, 10))).decode("ascii")
    links_text = "\n".join(
        [
            "https://cdn.example.com/red-shoe.png",
            "https://www.google.com/imgres?imgurl=https%3A%2F%2Fcdn.example.com%2Fgoogle-target.png&imgrefurl=https%3A%2F%2Fexample.com%2Fpage",
            "https://shop.example.com/product/green-mug",
            f"data:image/png;base64,{b64_data}",
            "https://broken.example.com/missing.jpg",
        ]
    )

    with TestClient(app) as client:
        assert client.post("/collections", json={"collection_id": "web_coll"}).status_code == 201

        res = client.post(
            "/collections/web_coll/items/from-links",
            json={
                "links": links_text,
                "group_id": "grp_web",
                "metadata": {"category": "imported"},
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["ingested_count"] == 4
        assert data["total_items"] == 4
        assert len(data["failed_items"]) == 1
        assert "missing.jpg" in data["failed_items"][0]["link"]

        items_page = client.get("/collections/web_coll/items").json()
        assert items_page["total"] == 4
        titles = [i["metadata"].get("page_title") for i in items_page["items"] if i["metadata"].get("page_title")]
        assert "Emerald Mug | Shop" in titles
        assert all(i["metadata"].get("category") == "imported" for i in items_page["items"])
        assert all(i["has_thumbnail"] is True for i in items_page["items"])

        # Visual search using pasted image_url (direct or Google imgres)
        search_res = client.post(
            "/collections/web_coll/search",
            json={
                "image_url": "https://www.google.com/imgres?imgurl=https%3A%2F%2Fcdn.example.com%2Fgoogle-target.png",
                "top_k": 2,
            },
        )
        assert search_res.status_code == 200, search_res.text
        sdata = search_res.json()
        assert sdata["query_modality"] == "image"
        assert sdata["total_results"] == 2
        assert sdata["results"][0]["metadata"].get("source_domain") == "cdn.example.com"

        # UI contains Paste Web Links controls
        ui_html = client.get("/").text
        assert "pasteLinksTextarea" in ui_html
        assert "searchImageUrlInput" in ui_html

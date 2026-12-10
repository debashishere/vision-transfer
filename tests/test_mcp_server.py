import pytest
from mcp_server import server


@pytest.mark.anyio
async def test_mcp_server_registers_expected_tools():
    """Verifies that the MCP server exposes the 4 expected tools with schemas."""
    tools = await server.list_tools()
    tool_names = {t.name for t in tools}

    assert "list_collections" in tool_names
    assert "semantic_text_search" in tool_names
    assert "visual_search" in tool_names
    assert "ingest_items" in tool_names


@pytest.mark.anyio
async def test_mcp_list_collections_returns_collections(tmp_path, monkeypatch):
    from core.collection_manager import collection_manager
    import json

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    collection_manager.create_collection(
        collection_id="apparel_test",
        description="Clothing and sneakers",
        metadata={"category": "fashion"},
    )

    result = await server.call_tool("list_collections", {})
    assert not result.is_error
    text_content = result.content[0].text
    data = json.loads(text_content)
    assert len(data) == 1
    assert data[0]["collection_id"] == "apparel_test"
    assert data[0]["description"] == "Clothing and sneakers"
    assert data[0]["total_items"] == 0


@pytest.mark.anyio
async def test_mcp_semantic_text_search(tmp_path, monkeypatch):
    import numpy as np
    from core.collection_manager import collection_manager
    from core.engine import engine

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    coll = collection_manager.create_collection("shoes_coll")
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.7
    v2[1] = 0.714

    coll.add_items(
        vectors=np.stack([v1, v2]),
        item_ids=["item_shoe_1", "item_shoe_2"],
        group_ids=["grp_nike", "grp_adidas"],
        metadatas=[{"brand": "Nike", "price": 120}, {"brand": "Adidas", "price": 90}],
    )

    query_vec = np.zeros(512, dtype=np.float32)
    query_vec[0] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: query_vec)

    result = await server.call_tool(
        "semantic_text_search",
        {
            "collection_id": "shoes_coll",
            "query_text": "running shoe",
            "top_k": 2,
        },
    )
    assert not result.is_error
    text_content = result.content[0].text
    import json
    data = json.loads(text_content)
    assert len(data["results"]) == 2
    assert data["results"][0]["item_id"] == "item_shoe_1"
    assert data["results"][0]["group_id"] == "grp_nike"
    assert data["results"][0]["similarity_score"] == 1.0
    assert data["results"][0]["metadata"]["brand"] == "Nike"


@pytest.mark.anyio
async def test_mcp_semantic_text_search_with_filter_and_missing_coll(tmp_path, monkeypatch):
    import numpy as np
    import json
    from core.collection_manager import collection_manager
    from core.engine import engine

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    # 1. Missing collection returns error
    res_missing = await server.call_tool("semantic_text_search", {"collection_id": "nonexistent", "query_text": "shoes"})
    data_missing = json.loads(res_missing.content[0].text)
    assert data_missing["status"] == "error"
    assert "not found" in data_missing["error"].lower()

    # 2. Filter test
    coll = collection_manager.create_collection("filtered_catalog")
    v1 = np.zeros(512, dtype=np.float32); v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32); v2[0] = 0.95
    coll.add_items(
        vectors=np.stack([v1, v2]),
        item_ids=["item_cheap", "item_expensive"],
        metadatas=[{"price": 50, "type": "shoe"}, {"price": 150, "type": "shoe"}],
    )
    query_vec = np.zeros(512, dtype=np.float32); query_vec[0] = 1.0
    monkeypatch.setattr(engine, "get_text_embedding", lambda text: query_vec)

    res_filtered = await server.call_tool(
        "semantic_text_search",
        {
            "collection_id": "filtered_catalog",
            "query_text": "shoe",
            "metadata_filter": {"price": {"$lte": 100}},
        },
    )
    data_filtered = json.loads(res_filtered.content[0].text)
    assert data_filtered["status"] == "success"
    assert len(data_filtered["results"]) == 1
    assert data_filtered["results"][0]["item_id"] == "item_cheap"


@pytest.mark.anyio
async def test_mcp_visual_search_local_path(tmp_path, monkeypatch):
    import numpy as np
    import json
    from PIL import Image
    from core.collection_manager import collection_manager
    from core.engine import engine

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    # Save a test query image
    img_path = tmp_path / "query_test.jpg"
    img = Image.new("RGB", (64, 64), color="blue")
    img.save(img_path)

    coll = collection_manager.create_collection("visual_catalog")
    v1 = np.zeros(512, dtype=np.float32); v1[0] = 1.0
    coll.add_items(
        vectors=v1.reshape(1, -1),
        item_ids=["product_blue_shirt"],
        group_ids=["grp_shirts"],
        metadatas=[{"color": "blue"}],
    )

    query_vec = np.zeros(512, dtype=np.float32); query_vec[0] = 1.0
    monkeypatch.setattr(engine, "get_embedding", lambda im: query_vec)

    res = await server.call_tool(
        "visual_search",
        {
            "collection_id": "visual_catalog",
            "image_path": str(img_path),
            "top_k": 1,
        },
    )
    assert not res.is_error
    data = json.loads(res.content[0].text)
    assert data["status"] == "success"
    assert data["query_modality"] == "image"
    assert len(data["results"]) == 1
    assert data["results"][0]["item_id"] == "product_blue_shirt"
    assert data["results"][0]["similarity_score"] == 1.0


@pytest.mark.anyio
async def test_mcp_visual_search_remote_url_and_errors(tmp_path, monkeypatch):
    import io
    import json
    import numpy as np
    from PIL import Image
    from core.collection_manager import collection_manager
    from core.engine import engine
    import httpx

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    coll = collection_manager.create_collection("remote_url_coll")
    v1 = np.zeros(512, dtype=np.float32); v1[0] = 1.0
    coll.add_items(vectors=v1.reshape(1, -1), item_ids=["item_remote"])

    # 1. Error when neither image_path nor image_url provided
    res_no_img = await server.call_tool("visual_search", {"collection_id": "remote_url_coll"})
    data_no_img = json.loads(res_no_img.content[0].text)
    assert data_no_img["status"] == "error"
    assert "either 'image_path' or 'image_url'" in data_no_img["error"].lower()

    # 2. Remote URL search with mocked httpx response
    dummy_img = Image.new("RGB", (32, 32), color="green")
    img_buf = io.BytesIO()
    dummy_img.save(img_buf, format="JPEG")
    fake_bytes = img_buf.getvalue()

    class MockHttpxResponse:
        status_code = 200
        content = fake_bytes

    class MockAsyncClient:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get(self, url, timeout=10.0):
            return MockHttpxResponse()

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    monkeypatch.setattr(engine, "get_embedding", lambda im: v1)

    res_url = await server.call_tool(
        "visual_search",
        {
            "collection_id": "remote_url_coll",
            "image_url": "https://example.com/item.jpg",
            "top_k": 1,
        },
    )
    data_url = json.loads(res_url.content[0].text)
    assert data_url["status"] == "success"
    assert data_url["total_results"] == 1
    assert data_url["results"][0]["item_id"] == "item_remote"


@pytest.mark.anyio
async def test_mcp_ingest_items(tmp_path, monkeypatch):
    import json
    import numpy as np
    from PIL import Image
    from core.collection_manager import collection_manager
    from core.engine import engine

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    coll = collection_manager.create_collection("catalog_ingest")

    # Create two test images
    img1_path = tmp_path / "img1.jpg"
    Image.new("RGB", (32, 32), color="red").save(img1_path)

    img2_path = tmp_path / "img2.jpg"
    Image.new("RGB", (32, 32), color="yellow").save(img2_path)

    fake_vec = np.ones(512, dtype=np.float32)
    fake_vec /= np.linalg.norm(fake_vec)
    monkeypatch.setattr(engine, "get_embedding", lambda im: fake_vec)

    items = [
        {
            "item_id": "item_1",
            "group_id": "group_a",
            "image_path": str(img1_path),
            "metadata": {"title": "Red Watch", "price": 200},
        },
        {
            "item_id": "item_2",
            "group_id": "group_b",
            "image_path": str(img2_path),
            "metadata": {"title": "Yellow Watch", "price": 180},
        },
    ]

    res = await server.call_tool(
        "ingest_items",
        {
            "collection_id": "catalog_ingest",
            "items": items,
        },
    )
    assert not res.is_error
    data = json.loads(res.content[0].text)
    assert data["status"] == "success"
    assert data["ingested_count"] == 2
    assert data["total_items"] == 2
    assert coll.total_items == 2


@pytest.mark.anyio
async def test_mcp_ingest_items_errors(tmp_path, monkeypatch):
    import json
    from core.collection_manager import collection_manager

    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)

    # 1. Non-existent collection
    res_no_coll = await server.call_tool("ingest_items", {"collection_id": "none", "items": [{"item_id": "1"}]})
    data_no_coll = json.loads(res_no_coll.content[0].text)
    assert data_no_coll["status"] == "error"
    assert "not found" in data_no_coll["error"].lower()

    # 2. Empty items
    coll = collection_manager.create_collection("valid_coll")
    res_empty = await server.call_tool("ingest_items", {"collection_id": "valid_coll", "items": []})
    data_empty = json.loads(res_empty.content[0].text)
    assert data_empty["status"] == "error"

    # 3. Item with missing image source is recorded in failed_items
    res_fail = await server.call_tool("ingest_items", {"collection_id": "valid_coll", "items": [{"item_id": "bad_item"}]})
    data_fail = json.loads(res_fail.content[0].text)
    assert data_fail["status"] == "success"
    assert data_fail["ingested_count"] == 0
    assert len(data_fail["failed_items"]) == 1
    assert data_fail["failed_items"][0]["item_id"] == "bad_item"


@pytest.mark.anyio
async def test_mcp_server_stdio_subprocess_e2e(tmp_path):
    """End-to-end integration test over stdio transport using ClientSession."""
    import os
    import sys
    import json
    from mcp.client.stdio import stdio_client, StdioServerParameters
    from mcp.client.session import ClientSession

    env = dict(os.environ)
    env["STORAGE_PATH"] = str(tmp_path)
    env["PYTHONPATH"] = "."

    params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
        env=env,
    )

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 1. Initialize MCP handshake
            init_result = await session.initialize()
            assert init_result is not None

            # 2. List tools and inspect JSON schemas
            tools_result = await session.list_tools()
            tool_map = {t.name: t for t in tools_result.tools}
            assert "list_models" in tool_map
            assert "create_collection" in tool_map
            assert "list_collections" in tool_map
            assert "semantic_text_search" in tool_map
            assert "visual_search" in tool_map
            assert "ingest_items" in tool_map

            # Check schemas
            create_coll_schema = tool_map["create_collection"].input_schema
            assert "collection_id" in create_coll_schema["properties"]
            assert "embedding_model_id" in create_coll_schema["properties"]
            assert "vision_enricher_id" in create_coll_schema["properties"]

            sem_search_schema = tool_map["semantic_text_search"].input_schema
            assert "collection_id" in sem_search_schema["properties"]
            assert "query_text" in sem_search_schema["properties"]
            assert "metadata_filter" in sem_search_schema["properties"]

            vis_search_schema = tool_map["visual_search"].input_schema
            assert "collection_id" in vis_search_schema["properties"]
            assert "image_path" in vis_search_schema["properties"]
            assert "image_url" in vis_search_schema["properties"]

            ingest_schema = tool_map["ingest_items"].input_schema
            assert "collection_id" in ingest_schema["properties"]
            assert "items" in ingest_schema["properties"]

            # 3. Call tools over stdio
            models_res = await session.call_tool("list_models", {})
            assert not models_res.is_error
            models_payload = json.loads(models_res.content[0].text)
            assert models_payload["status"] == "success"
            assert any(m["model_id"] == "openai/clip-vit-base-patch32" for m in models_payload["models"])

            call_res = await session.call_tool("list_collections", {})
            assert not call_res.is_error
            content = call_res.content[0].text
            collections = json.loads(content)
            assert isinstance(collections, list)
            assert len(collections) == 0










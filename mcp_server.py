"""Model Context Protocol (MCP) Server for Domain-Agnostic Visual Search & Retrieval."""

import json
from typing import Any, Dict, List, Optional
from mcp.server.mcpserver import MCPServer
from core.collection_manager import collection_manager
from core.engine import engine

server = MCPServer("vision-transfer")


@server.tool()
async def list_collections() -> str:
    """List all available collections, item counts, and status summaries."""
    collections = collection_manager.list_collections()
    return json.dumps(collections, indent=2)


@server.tool()
async def semantic_text_search(
    collection_id: str,
    query_text: str,
    top_k: int = 5,
    group_by: bool = False,
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> str:
    """Search a collection using natural language text."""
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        return json.dumps(
            {
                "status": "error",
                "error": f"Collection '{collection_id}' not found.",
                "results": [],
            },
            indent=2,
        )

    if coll.total_items == 0:
        return json.dumps(
            {
                "status": "success",
                "collection_id": collection_id,
                "query_modality": "text",
                "query_text": query_text,
                "total_results": 0,
                "results": [],
            },
            indent=2,
        )

    try:
        query_vector = engine.get_text_embedding(query_text)
    except Exception as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Failed to compute text embedding: {e}",
                "results": [],
            },
            indent=2,
        )

    results = coll.search(
        query_vector=query_vector,
        top_k=top_k,
        group_by=group_by,
        filter_dict=metadata_filter,
    )

    return json.dumps(
        {
            "status": "success",
            "collection_id": collection_id,
            "query_modality": "text",
            "query_text": query_text,
            "total_results": len(results),
            "results": results,
        },
        indent=2,
    )


@server.tool()
async def visual_search(
    collection_id: str,
    image_path: Optional[str] = None,
    image_url: Optional[str] = None,
    top_k: int = 5,
    group_by: bool = False,
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> str:
    """Search a collection using an image from a local path or public URL."""
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        return json.dumps(
            {
                "status": "error",
                "error": f"Collection '{collection_id}' not found.",
                "results": [],
            },
            indent=2,
        )

    if not image_path and not image_url:
        return json.dumps(
            {
                "status": "error",
                "error": "Either 'image_path' or 'image_url' must be provided.",
                "results": [],
            },
            indent=2,
        )

    if coll.total_items == 0:
        return json.dumps(
            {
                "status": "success",
                "collection_id": collection_id,
                "query_modality": "image",
                "total_results": 0,
                "results": [],
            },
            indent=2,
        )

    import io
    from PIL import Image
    import httpx

    image = None
    if image_path:
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Failed to load image from path '{image_path}': {e}",
                    "results": [],
                },
                indent=2,
            )
    elif image_url:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(image_url, timeout=10.0)
                if resp.status_code != 200:
                    return json.dumps(
                        {
                            "status": "error",
                            "error": f"Failed to fetch image from URL '{image_url}': HTTP {resp.status_code}",
                            "results": [],
                        },
                        indent=2,
                    )
                image = Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception as e:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Failed to fetch or decode image from URL '{image_url}': {e}",
                    "results": [],
                },
                indent=2,
            )

    try:
        query_vector = engine.get_embedding(image)
    except Exception as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Failed to compute image embedding: {e}",
                "results": [],
            },
            indent=2,
        )

    results = coll.search(
        query_vector=query_vector,
        top_k=top_k,
        group_by=group_by,
        filter_dict=metadata_filter,
    )

    return json.dumps(
        {
            "status": "success",
            "collection_id": collection_id,
            "query_modality": "image",
            "image_source": image_path if image_path else image_url,
            "total_results": len(results),
            "results": results,
        },
        indent=2,
    )



@server.tool()
async def ingest_items(
    collection_id: str,
    items: List[Dict[str, Any]],
) -> str:
    """Ingest catalog items with images into a collection."""
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        return json.dumps(
            {
                "status": "error",
                "error": f"Collection '{collection_id}' not found.",
            },
            indent=2,
        )

    if not items:
        return json.dumps(
            {
                "status": "error",
                "error": "No items provided for ingestion.",
            },
            indent=2,
        )

    import io
    import numpy as np
    from PIL import Image
    import httpx

    vectors = []
    item_ids = []
    group_ids = []
    metadatas = []
    failed_items = []

    async with httpx.AsyncClient() as http_client:
        for idx, item in enumerate(items):
            item_id = item.get("item_id")
            if not item_id:
                failed_items.append({"index": idx, "error": "Missing 'item_id'"})
                continue

            group_id = item.get("group_id")
            metadata = item.get("metadata")
            image_path = item.get("image_path")
            image_url = item.get("image_url")

            image = None
            if image_path:
                try:
                    image = Image.open(image_path).convert("RGB")
                except Exception as e:
                    failed_items.append({"item_id": item_id, "error": f"Cannot open image path '{image_path}': {e}"})
                    continue
            elif image_url:
                try:
                    resp = await http_client.get(image_url, timeout=10.0)
                    if resp.status_code != 200:
                        failed_items.append({"item_id": item_id, "error": f"HTTP {resp.status_code} fetching URL '{image_url}'"})
                        continue
                    image = Image.open(io.BytesIO(resp.content)).convert("RGB")
                except Exception as e:
                    failed_items.append({"item_id": item_id, "error": f"Error fetching image URL '{image_url}': {e}"})
                    continue
            else:
                failed_items.append({"item_id": item_id, "error": "Neither 'image_path' nor 'image_url' provided"})
                continue

            try:
                vec = engine.get_embedding(image)
                vectors.append(vec)
                item_ids.append(item_id)
                group_ids.append(group_id)
                metadatas.append(metadata)
            except Exception as e:
                failed_items.append({"item_id": item_id, "error": f"Failed to compute embedding: {e}"})

    if vectors:
        stacked_vectors = np.stack(vectors)
        coll.add_items(
            vectors=stacked_vectors,
            item_ids=item_ids,
            group_ids=group_ids,
            metadatas=metadatas,
        )

    return json.dumps(
        {
            "status": "success",
            "collection_id": collection_id,
            "ingested_count": len(item_ids),
            "total_items": coll.total_items,
            "failed_items": failed_items,
        },
        indent=2,
    )



def main():
    import contextlib
    import sys

    with contextlib.redirect_stdout(sys.stderr):
        collection_manager.rehydrate_all()
        try:
            engine.initialize()
        except Exception as e:
            print(f"Warning: Engine initialization deferred: {e}", file=sys.stderr)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()


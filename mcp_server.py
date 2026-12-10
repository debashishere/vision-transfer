"""Model Context Protocol (MCP) Server for Domain-Agnostic Visual Search & Retrieval."""

import json
import time
from typing import Any, Dict, List, Optional
from mcp.server.mcpserver import MCPServer
from core.collection_manager import collection_manager
from core.enrichment import enrich_item_metadata_best_effort
from core.engine import engine
from core.model_registry import UnknownModelError, UnsupportedModalityError, model_registry
from core.observability import emit_event, observe_histogram, record_embedding_latency, track_request

server = MCPServer("vision-transfer")


@server.tool()
async def list_models() -> str:
    """List available Embedding Providers and Vision Enrichers with capabilities and load status."""
    with track_request("mcp", "list_models"):
        return json.dumps(
            {
                "status": "success",
                "default_embedding_model": model_registry.default_model_id,
                "models": model_registry.list_models(),
            },
            indent=2,
        )


@server.tool()
async def create_collection(
    collection_id: str,
    description: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    embedding_model_id: Optional[str] = None,
    vision_enricher_id: Optional[str] = None,
) -> str:
    """Create a collection bound to an Embedding Provider and optional Vision Enricher."""
    with track_request("mcp", "create_collection"):
        try:
            coll = collection_manager.create_collection(
                collection_id=collection_id,
                description=description,
                metadata=metadata,
                embedding_model_id=embedding_model_id,
                vision_enricher_id=vision_enricher_id,
            )
            provider = model_registry.resolve_embedding_provider(coll.embedding_model_id)
            return json.dumps(
                {
                    "status": "success",
                    "collection_id": coll.collection_id,
                    "embedding_model_id": coll.embedding_model_id,
                    "dimension": coll.dimension,
                    "supports_text": bool(provider.supports_text),
                    "vision_enricher_id": coll.vision_enricher_id,
                    "message": "Collection created successfully.",
                },
                indent=2,
            )
        except ValueError as e:
            return json.dumps(
                {
                    "status": "error",
                    "error_type": "validation_error",
                    "error": str(e),
                },
                indent=2,
            )


def _resolve_supports_text(embedding_model_id: Optional[str]) -> Optional[bool]:
    if not embedding_model_id:
        return None
    try:
        return bool(model_registry.resolve_embedding_provider(embedding_model_id).supports_text)
    except UnknownModelError:
        return None


def _collection_binding_fields(coll: Any) -> Dict[str, Any]:
    return {
        "embedding_model_id": coll.embedding_model_id,
        "dimension": coll.dimension,
        "vision_enricher_id": coll.vision_enricher_id,
        "supports_text": _resolve_supports_text(coll.embedding_model_id),
    }


@server.tool()
async def list_collections() -> str:
    """List all available collections, item counts, and status summaries."""
    with track_request("mcp", "list_collections"):
        collections = []
        for summary in collection_manager.list_collections():
            enriched_summary = dict(summary)
            enriched_summary["supports_text"] = _resolve_supports_text(
                summary.get("embedding_model_id")
            )
            collections.append(enriched_summary)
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
    with track_request("mcp", "semantic_text_search") as (request_id, start):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="text",
                error_type="collection_not_found",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Collection '{collection_id}' not found.",
                    "results": [],
                },
                indent=2,
            )

        if not isinstance(query_text, str) or not query_text.strip():
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="text",
                adapter_version=coll.adapter_version,
                error_type="missing_query",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": "Field 'query_text' cannot be empty.",
                    "results": [],
                },
                indent=2,
            )

        if top_k < 1:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="text",
                adapter_version=coll.adapter_version,
                error_type="validation_error",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": "Field 'top_k' must be >= 1.",
                    "results": [],
                },
                indent=2,
            )

        def _unsupported_text_response(detail: str) -> str:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="text",
                adapter_version=coll.adapter_version,
                error_type="unsupported_modality",
                error=detail,
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error_type": "unsupported_modality",
                    "collection_id": collection_id,
                    "embedding_model_id": coll.embedding_model_id,
                    "dimension": coll.dimension,
                    "vision_enricher_id": coll.vision_enricher_id,
                    "supports_text": False,
                    "error": detail,
                    "results": [],
                },
                indent=2,
            )

        try:
            provider = model_registry.resolve_embedding_provider(coll.embedding_model_id)
        except UnknownModelError as e:
            return json.dumps(
                {
                    "status": "error",
                    "error_type": "unknown_model",
                    "collection_id": collection_id,
                    "embedding_model_id": coll.embedding_model_id,
                    "error": str(e),
                    "results": [],
                },
                indent=2,
            )
        if not provider.supports_text:
            return _unsupported_text_response(
                f"Collection '{collection_id}' is bound to image-only embedding model "
                f"'{coll.embedding_model_id}' and does not support text search."
            )

        if coll.total_items == 0:
            elapsed_s = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_search_latency_seconds",
                elapsed_s,
                labels={"collection_id": collection_id, "modality": "text"},
            )
            emit_event(
                "search_completed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="text",
                adapter_version=coll.adapter_version,
                result_count=0,
                total_results=0,
                duration_ms=elapsed_s * 1000,
            )
            return json.dumps(
                {
                    "status": "success",
                    "collection_id": collection_id,
                    **_collection_binding_fields(coll),
                    "query_modality": "text",
                    "query_text": query_text,
                    "total_results": 0,
                    "results": [],
                },
                indent=2,
            )

        try:
            emb_start = time.perf_counter()
            provider = model_registry.get_embedding_provider(coll.embedding_model_id)
            query_vector = provider.embed_text(query_text)
            record_embedding_latency("text", provider.model_id, time.perf_counter() - emb_start)
        except UnsupportedModalityError as e:
            return _unsupported_text_response(str(e))
        except Exception as e:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="text",
                adapter_version=coll.adapter_version,
                error_type="embedding_error",
                error=str(e),
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Failed to compute text embedding: {e}",
                    "results": [],
                },
                indent=2,
            )

        try:
            results = coll.search(
                query_vector=query_vector,
                top_k=top_k,
                group_by=group_by,
                filter_dict=metadata_filter,
            )
        except Exception as e:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="text",
                adapter_version=coll.adapter_version,
                error_type=type(e).__name__,
                error=str(e),
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Search execution failed: {e}",
                    "results": [],
                },
                indent=2,
            )
        elapsed_s = time.perf_counter() - start
        observe_histogram(
            "vision_transfer_search_latency_seconds",
            elapsed_s,
            labels={"collection_id": collection_id, "modality": "text"},
        )
        emit_event(
            "search_completed",
            request_id=request_id,
            collection_id=collection_id,
            query_modality="text",
            adapter_version=coll.adapter_version,
            result_count=len(results),
            total_results=len(results),
            duration_ms=elapsed_s * 1000,
        )

        return json.dumps(
            {
                "status": "success",
                "collection_id": collection_id,
                **_collection_binding_fields(coll),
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
    with track_request("mcp", "visual_search") as (request_id, start):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="image",
                error_type="collection_not_found",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Collection '{collection_id}' not found.",
                    "results": [],
                },
                indent=2,
            )

        if bool(image_path) == bool(image_url):
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="image",
                adapter_version=coll.adapter_version,
                error_type="missing_query" if (not image_path and not image_url) else "ambiguous_query",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": (
                        "Either 'image_path' or 'image_url' must be provided."
                        if (not image_path and not image_url)
                        else "Provide either 'image_path' or 'image_url', not both."
                    ),
                    "results": [],
                },
                indent=2,
            )

        if top_k < 1:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="image",
                adapter_version=coll.adapter_version,
                error_type="validation_error",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": "Field 'top_k' must be >= 1.",
                    "results": [],
                },
                indent=2,
            )

        if coll.total_items == 0:
            elapsed_s = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_search_latency_seconds",
                elapsed_s,
                labels={"collection_id": collection_id, "modality": "image"},
            )
            emit_event(
                "search_completed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="image",
                adapter_version=coll.adapter_version,
                result_count=0,
                total_results=0,
                duration_ms=elapsed_s * 1000,
            )
            return json.dumps(
                {
                    "status": "success",
                    "collection_id": collection_id,
                    **_collection_binding_fields(coll),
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
                with Image.open(image_path) as raw_img:
                    image = raw_img.convert("RGB")
            except Exception as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality="image",
                    adapter_version=coll.adapter_version,
                    error_type="image_decode_error",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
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
                        emit_event(
                            "search_failed",
                            request_id=request_id,
                            collection_id=collection_id,
                            query_modality="image",
                            adapter_version=coll.adapter_version,
                            error_type="image_fetch_error",
                            result_count=0,
                            duration_ms=(time.perf_counter() - start) * 1000,
                        )
                        return json.dumps(
                            {
                                "status": "error",
                                "error": f"Failed to fetch image from URL '{image_url}': HTTP {resp.status_code}",
                                "results": [],
                            },
                            indent=2,
                        )
                    with Image.open(io.BytesIO(resp.content)) as raw_img:
                        image = raw_img.convert("RGB")
            except Exception as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality="image",
                    adapter_version=coll.adapter_version,
                    error_type="image_fetch_error",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                return json.dumps(
                    {
                        "status": "error",
                        "error": f"Failed to fetch or decode image from URL '{image_url}': {e}",
                        "results": [],
                    },
                    indent=2,
                )

        try:
            emb_start = time.perf_counter()
            provider = model_registry.get_embedding_provider(coll.embedding_model_id)
            query_vector = provider.embed_image(image)
            record_embedding_latency("image", provider.model_id, time.perf_counter() - emb_start)
        except Exception as e:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="image",
                adapter_version=coll.adapter_version,
                error_type="embedding_error",
                error=str(e),
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Failed to compute image embedding: {e}",
                    "results": [],
                },
                indent=2,
            )

        try:
            results = coll.search(
                query_vector=query_vector,
                top_k=top_k,
                group_by=group_by,
                filter_dict=metadata_filter,
            )
        except Exception as e:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality="image",
                adapter_version=coll.adapter_version,
                error_type=type(e).__name__,
                error=str(e),
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Search execution failed: {e}",
                    "results": [],
                },
                indent=2,
            )
        elapsed_s = time.perf_counter() - start
        observe_histogram(
            "vision_transfer_search_latency_seconds",
            elapsed_s,
            labels={"collection_id": collection_id, "modality": "image"},
        )
        emit_event(
            "search_completed",
            request_id=request_id,
            collection_id=collection_id,
            query_modality="image",
            adapter_version=coll.adapter_version,
            result_count=len(results),
            total_results=len(results),
            duration_ms=elapsed_s * 1000,
        )

        return json.dumps(
            {
                "status": "success",
                "collection_id": collection_id,
                **_collection_binding_fields(coll),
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
    with track_request("mcp", "ingest_items") as (request_id, start):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            emit_event(
                "ingestion_failed",
                request_id=request_id,
                collection_id=collection_id,
                error_type="collection_not_found",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Collection '{collection_id}' not found.",
                },
                indent=2,
            )

        if not items:
            emit_event(
                "ingestion_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="empty_payload",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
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
        seen_item_ids = set()
        group_ids = []
        metadatas = []
        failed_items = []
        warnings: List[Dict[str, Any]] = []
        provider = None

        async with httpx.AsyncClient() as http_client:
            for idx, item in enumerate(items):
                item_start = time.perf_counter()
                item_id = item.get("item_id")
                if not item_id:
                    failed_items.append({"index": idx, "error": "Missing 'item_id'"})
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        error_type="missing_item_id",
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )
                    continue
                if item_id in seen_item_ids:
                    failed_items.append({"item_id": item_id, "error": f"Duplicate item_id '{item_id}' in batch"})
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        item_id=item_id,
                        error_type="duplicate_item_id",
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )
                    continue

                group_id = item.get("group_id")
                metadata = item.get("metadata")
                image_path = item.get("image_path")
                image_url = item.get("image_url")

                if bool(image_path) == bool(image_url):
                    err_msg = (
                        "Neither 'image_path' nor 'image_url' provided"
                        if (not image_path and not image_url)
                        else "Provide either 'image_path' or 'image_url', not both"
                    )
                    failed_items.append({"item_id": item_id, "error": err_msg})
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        item_id=item_id,
                        error_type="invalid_source",
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )
                    continue

                image = None
                if image_path:
                    try:
                        with Image.open(image_path) as raw_img:
                            image = raw_img.convert("RGB")
                    except Exception as e:
                        failed_items.append({"item_id": item_id, "error": f"Cannot open image path '{image_path}': {e}"})
                        emit_event(
                            "ingestion_item_failed",
                            count_as_request=False,
                            request_id=request_id,
                            collection_id=collection_id,
                            adapter_version=coll.adapter_version,
                            item_id=item_id,
                            error_type=type(e).__name__,
                            error=str(e),
                            result_count=0,
                            duration_ms=(time.perf_counter() - item_start) * 1000,
                        )
                        continue
                elif image_url:
                    try:
                        resp = await http_client.get(image_url, timeout=10.0)
                        if resp.status_code != 200:
                            failed_items.append({"item_id": item_id, "error": f"HTTP {resp.status_code} fetching URL '{image_url}'"})
                            emit_event(
                                "ingestion_item_failed",
                                count_as_request=False,
                                request_id=request_id,
                                collection_id=collection_id,
                                adapter_version=coll.adapter_version,
                                item_id=item_id,
                                error_type="image_fetch_error",
                                result_count=0,
                                duration_ms=(time.perf_counter() - item_start) * 1000,
                            )
                            continue
                        with Image.open(io.BytesIO(resp.content)) as raw_img:
                            image = raw_img.convert("RGB")
                    except Exception as e:
                        failed_items.append({"item_id": item_id, "error": f"Error fetching image URL '{image_url}': {e}"})
                        emit_event(
                            "ingestion_item_failed",
                            count_as_request=False,
                            request_id=request_id,
                            collection_id=collection_id,
                            adapter_version=coll.adapter_version,
                            item_id=item_id,
                            error_type=type(e).__name__,
                            error=str(e),
                            result_count=0,
                            duration_ms=(time.perf_counter() - item_start) * 1000,
                        )
                        continue

                try:
                    emb_start = time.perf_counter()
                    if provider is None:
                        provider = model_registry.get_embedding_provider(coll.embedding_model_id)
                    vec = provider.embed_image(image)
                    record_embedding_latency("image", provider.model_id, time.perf_counter() - emb_start)
                    merged_metadata = await enrich_item_metadata_best_effort(
                        coll=coll,
                        item_id=item_id,
                        image=image,
                        caller_metadata=metadata,
                        request_id=request_id,
                        warnings=warnings,
                    )
                    seen_item_ids.add(item_id)
                    vectors.append(vec)
                    item_ids.append(item_id)
                    group_ids.append(group_id)
                    metadatas.append(merged_metadata)
                except Exception as e:
                    failed_items.append({"item_id": item_id, "error": f"Failed to compute embedding: {e}"})
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        item_id=item_id,
                        error_type=type(e).__name__,
                        error=str(e),
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )

        if vectors:
            try:
                stacked_vectors = np.stack(vectors)
                coll.add_items(
                    vectors=stacked_vectors,
                    item_ids=item_ids,
                    group_ids=group_ids,
                    metadatas=metadatas,
                )
                emit_event(
                    "items_ingested",
                    request_id=request_id,
                    collection_id=collection_id,
                    adapter_version=coll.adapter_version,
                    result_count=len(item_ids),
                    ingested_count=len(item_ids),
                    total_items=coll.total_items,
                    failed_count=len(failed_items),
                    warning_count=len(warnings),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
            except Exception as e:
                emit_event(
                    "ingestion_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    adapter_version=coll.adapter_version,
                    error_type="persist_error",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                return json.dumps(
                    {
                        "status": "error",
                        "collection_id": collection_id,
                        **_collection_binding_fields(coll),
                        "error": f"Failed to persist items: {e}",
                        "ingested_count": 0,
                        "total_items": coll.total_items,
                        "failed_items": failed_items,
                        "warnings": warnings,
                    },
                    indent=2,
                )
        else:
            emit_event(
                "ingestion_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="all_items_failed",
                failed_items_count=len(failed_items),
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        return json.dumps(
            {
                "status": "success",
                "collection_id": collection_id,
                **_collection_binding_fields(coll),
                "ingested_count": len(item_ids),
                "total_items": coll.total_items,
                "failed_items": failed_items,
                "warnings": warnings,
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


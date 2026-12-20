import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.collection_manager import CollectionModelConflictError, collection_manager
from core.enrichment import enrich_item_metadata_best_effort, merge_item_metadata
from core.engine import ModelNotReadyError, engine
from core.model_registry import UnsupportedModalityError, model_registry
from core.observability import (
    emit_event,
    get_metrics_registry,
    get_recent_events,
    observability_context,
    observe_histogram,
    record_embedding_latency,
    render_prometheus_metrics,
    track_request,
)
from core.url_fetcher import (
    DEFAULT_BROWSER_HEADERS,
    fetch_image_from_url,
    generate_item_id_from_url,
    parse_links_input,
)
from service import domain_adapter

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Auto-discover and re-hydrate persisted collections on startup
    collection_manager.rehydrate_all()
    # Startup: Load model into memory if available
    try:
        engine.initialize()
    except Exception as e:
        print(f"Warning: Engine initialization deferred: {e}")
    yield
    print("Shutting down service.")

app = FastAPI(
    title="Vision Transfer",
    description="Domain-Agnostic Visual Search & Retrieval Service",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=[
        {"name": "Collections", "description": "Create, inspect, and delete isolated vector collections."},
        {"name": "Search", "description": "Search collections using text or image queries."},
        {"name": "Active Learning", "description": "Sample uncertain items and train collection adapters."},
        {"name": "Demo", "description": "Built-in demo datasets, sample queries, and one-click catalog seeding."},
        {"name": "System", "description": "Service health, observability, evaluation, and training controls."},
    ],
)

PROJECT_ROOT = Path(__file__).resolve().parent
UI_DIR = PROJECT_ROOT / "ui"
if UI_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

# --- COLLECTION ENDPOINTS ---

class CreateCollectionRequest(BaseModel):
    collection_id: str
    description: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    embedding_model_id: Optional[str] = None
    vision_enricher_id: Optional[str] = None


class UpdateCollectionRequest(BaseModel):
    description: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    embedding_model_id: Optional[str] = None


class CollectionItemRequest(BaseModel):
    item_id: str
    image_path: Optional[str] = None
    image_url: Optional[str] = None
    group_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class CollectionItemsRequest(BaseModel):
    items: List[CollectionItemRequest]

@app.post("/collections", status_code=201, tags=["Collections"])
def create_collection(payload: CreateCollectionRequest):
    with track_request("rest", "create_collection"):
        try:
            coll = collection_manager.create_collection(
                collection_id=payload.collection_id,
                description=payload.description,
                metadata=payload.metadata,
                embedding_model_id=payload.embedding_model_id,
                vision_enricher_id=payload.vision_enricher_id,
            )
            return {
                "status": "success",
                "collection_id": coll.collection_id,
                "embedding_model_id": coll.embedding_model_id,
                "dimension": coll.dimension,
                "vision_enricher_id": coll.vision_enricher_id,
                "message": "Collection created successfully.",
            }
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

@app.get("/collections", tags=["Collections"])
def list_collections():
    with track_request("rest", "list_collections"):
        return {
            "status": "success",
            "collections": collection_manager.list_collections(),
        }


@app.get("/collections/{collection_id}", tags=["Collections"])
def get_collection_detail(collection_id: str):
    with track_request("rest", "get_collection"):
        summary = collection_manager.get_collection_summary(collection_id)
        if summary is None:
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )
        return {
            "status": "success",
            "collection": summary,
        }


@app.get("/collections/{collection_id}/items", tags=["Collections"])
def list_collection_items(
    collection_id: str,
    limit: int = Query(default=48, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    group_id: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
):
    with track_request("rest", "list_collection_items"):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )
        page = coll.list_items(limit=limit, offset=offset, group_id=group_id, query=q)
        return {
            "status": "success",
            "collection_id": collection_id,
            **page,
        }


@app.get("/collections/{collection_id}/items/{item_id}/image", tags=["Collections"])
def get_collection_item_image(collection_id: str, item_id: str):
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_id}' not found.",
        )
    thumb_path = coll.get_thumbnail_path(item_id)
    if thumb_path is not None:
        return FileResponse(str(thumb_path), media_type="image/webp")
    item = coll.get_item(item_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail=f"Item '{item_id}' not found in collection '{collection_id}'.",
        )
    raw_path = (item.get("metadata") or {}).get("image_path")
    if isinstance(raw_path, str) and raw_path.strip():
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        else:
            candidate = candidate.resolve()
        try:
            candidate.relative_to(PROJECT_ROOT)
            if candidate.is_file():
                return FileResponse(str(candidate))
        except ValueError:
            pass
    raise HTTPException(
        status_code=404,
        detail=f"No stored image preview for item '{item_id}'.",
    )


@app.patch("/collections/{collection_id}", tags=["Collections"])
def update_collection(collection_id: str, payload: UpdateCollectionRequest):
    with track_request("rest", "update_collection"):
        try:
            coll = collection_manager.update_collection(
                collection_id=collection_id,
                description=payload.description,
                metadata=payload.metadata,
                embedding_model_id=payload.embedding_model_id,
            )
        except CollectionModelConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if coll is None:
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )
        return {
            "status": "success",
            "collection_id": coll.collection_id,
            "embedding_model_id": coll.embedding_model_id,
            "dimension": coll.dimension,
            "message": "Collection updated successfully.",
        }

@app.delete("/collections/{collection_id}", tags=["Collections"])
def delete_collection(collection_id: str):
    with track_request("rest", "delete_collection") as (request_id, start):
        try:
            deleted = collection_manager.delete_collection(collection_id)
        except ValueError as exc:
            emit_event(
                "collection_delete_failed",
                request_id=request_id,
                collection_id=collection_id,
                error_type="validation_error",
                error=str(exc),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(status_code=400, detail=str(exc))
        if not deleted:
            emit_event(
                "collection_delete_failed",
                request_id=request_id,
                collection_id=collection_id,
                error_type="collection_not_found",
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )
        return {
            "status": "success",
            "collection_id": collection_id,
            "message": "Collection deleted successfully.",
        }


def _persist_ingested_batch(
    *,
    coll: Any,
    collection_id: str,
    request_id: str,
    start: float,
    vectors: List[Any],
    item_ids: List[str],
    group_ids: List[Optional[str]],
    metadatas: List[Optional[Dict[str, Any]]],
    failed_items: List[Dict[str, Any]],
    warnings: List[Dict[str, Any]],
    thumbnails: Optional[List[Tuple[str, Any]]] = None,
) -> Dict[str, Any]:
    import numpy as np

    if vectors:
        try:
            coll.add_items(
                vectors=np.stack(vectors),
                item_ids=item_ids,
                group_ids=group_ids,
                metadatas=metadatas,
            )
            if thumbnails:
                for thumb_item_id, thumb_img in thumbnails:
                    coll.save_thumbnail(thumb_item_id, thumb_img)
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
        except Exception as exc:
            emit_event(
                "ingestion_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="persist_error",
                error=str(exc),
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(status_code=400, detail=f"Failed to persist items: {exc}")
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

    return {
        "status": "success",
        "collection_id": collection_id,
        "ingested_count": len(item_ids),
        "total_items": coll.total_items,
        "failed_items": failed_items,
        "warnings": warnings,
    }


def _parse_upload_item_ids(form: Any, expected_count: int) -> List[str]:
    raw_list = form.getlist("item_ids")
    if not raw_list:
        raise HTTPException(status_code=400, detail="Field 'item_ids' is required.")
    if len(raw_list) == 1:
        raw_val = str(raw_list[0]).strip()
        if raw_val.startswith("["):
            try:
                parsed = json.loads(raw_val)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid 'item_ids' JSON: {exc}")
            if not isinstance(parsed, list):
                raise HTTPException(status_code=400, detail="Field 'item_ids' must be a JSON array.")
            ids = [str(v).strip() for v in parsed]
        else:
            ids = [part.strip() for part in raw_val.split(",") if part.strip()]
    else:
        ids = [str(v).strip() for v in raw_list]

    if len(ids) != expected_count or any(not item_id for item_id in ids):
        raise HTTPException(
            status_code=400,
            detail=f"Field 'item_ids' must contain exactly {expected_count} non-empty item IDs.",
        )
    return ids


def _parse_upload_metadata(raw_metadata: Any, expected_count: int) -> List[Optional[Dict[str, Any]]]:
    if raw_metadata in (None, ""):
        return [None] * expected_count
    if isinstance(raw_metadata, str):
        try:
            parsed = json.loads(raw_metadata)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Field 'metadata' must be valid JSON: {exc}")
    else:
        parsed = raw_metadata

    if isinstance(parsed, dict):
        return [dict(parsed) for _ in range(expected_count)]
    if isinstance(parsed, list) and len(parsed) == expected_count:
        out: List[Optional[Dict[str, Any]]] = []
        for entry in parsed:
            if entry is not None and not isinstance(entry, dict):
                raise HTTPException(
                    status_code=400,
                    detail="Each element in 'metadata' array must be a JSON object or null.",
                )
            out.append(dict(entry) if entry is not None else None)
        return out
    raise HTTPException(
        status_code=400,
        detail="Field 'metadata' must be a JSON object or an array matching the uploaded files.",
    )


@app.post("/collections/{collection_id}/items", tags=["Collections"])
async def ingest_collection_items(collection_id: str, payload: CollectionItemsRequest):
    """Ingest collection items from local image paths or remote image URLs."""
    with track_request("rest", "ingest_items") as (request_id, start):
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
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )
        if not payload.items:
            emit_event(
                "ingestion_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="empty_payload",
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(status_code=400, detail="Field 'items' cannot be empty.")

        import io
        import httpx
        from PIL import Image

        vectors = []
        item_ids = []
        seen_item_ids = set()
        group_ids = []
        metadatas = []
        failed_items = []
        warnings: List[Dict[str, Any]] = []
        thumbnails: List[Tuple[str, Any]] = []
        provider = None

        async with httpx.AsyncClient(headers=DEFAULT_BROWSER_HEADERS, follow_redirects=True) as http_client:
            for item in payload.items:
                item_start = time.perf_counter()
                if item.item_id in seen_item_ids:
                    err_msg = f"Duplicate item_id '{item.item_id}' in batch."
                    failed_items.append({"item_id": item.item_id, "error": err_msg})
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        item_id=item.item_id,
                        error_type="duplicate_item_id",
                        error=err_msg,
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )
                    continue
                if bool(item.image_path) == bool(item.image_url):
                    err_msg = "Provide exactly one of 'image_path' or 'image_url'."
                    failed_items.append({
                        "item_id": item.item_id,
                        "error": err_msg,
                    })
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        item_id=item.item_id,
                        error_type="invalid_source",
                        error=err_msg,
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )
                    continue

                try:
                    embedding_start = time.perf_counter()
                    caller_meta = item.metadata
                    if item.image_path:
                        with Image.open(item.image_path) as raw_img:
                            image = raw_img.convert("RGB")
                    else:
                        image, url_meta = await fetch_image_from_url(item.image_url, http_client)
                        if url_meta:
                            caller_meta = merge_item_metadata(item.metadata, url_meta)

                    if provider is None:
                        provider = model_registry.get_embedding_provider(coll.embedding_model_id)
                    vector = provider.embed_image(image)
                    record_embedding_latency("image", provider.model_id, time.perf_counter() - embedding_start)
                    merged_metadata = await enrich_item_metadata_best_effort(
                        coll=coll,
                        item_id=item.item_id,
                        image=image,
                        caller_metadata=caller_meta,
                        request_id=request_id,
                        warnings=warnings,
                    )
                    seen_item_ids.add(item.item_id)
                    vectors.append(vector)
                    item_ids.append(item.item_id)
                    group_ids.append(item.group_id)
                    metadatas.append(merged_metadata)
                    thumbnails.append((item.item_id, image))
                except ModelNotReadyError as exc:
                    emit_event(
                        "ingestion_failed",
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        error_type="model_not_ready",
                        error=str(exc),
                        result_count=0,
                        duration_ms=(time.perf_counter() - start) * 1000,
                    )
                    raise HTTPException(status_code=503, detail=str(exc))
                except Exception as exc:
                    failed_items.append({
                        "item_id": item.item_id,
                        "error": str(exc),
                    })
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        item_id=item.item_id,
                        error_type=type(exc).__name__,
                        error=str(exc),
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )

        return _persist_ingested_batch(
            coll=coll,
            collection_id=collection_id,
            request_id=request_id,
            start=start,
            vectors=vectors,
            item_ids=item_ids,
            group_ids=group_ids,
            metadatas=metadatas,
            failed_items=failed_items,
            warnings=warnings,
            thumbnails=thumbnails,
        )


@app.post("/collections/{collection_id}/items/upload", tags=["Collections"])
async def upload_collection_items(collection_id: str, request: Request):
    """Ingest collection items via direct multipart binary image uploads."""
    with track_request("rest", "upload_items") as (request_id, start):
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
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )

        form = await request.form()
        files = form.getlist("files") or form.getlist("file")
        if not files:
            raise HTTPException(status_code=400, detail="Field 'files' cannot be empty.")
        for upload in files:
            if not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="All 'files' entries must be uploaded image files.")

        parsed_item_ids = _parse_upload_item_ids(form, len(files))
        group_id_val = form.get("group_id")
        group_id = str(group_id_val).strip() if isinstance(group_id_val, str) and group_id_val.strip() else None
        parsed_metadatas = _parse_upload_metadata(form.get("metadata"), len(files))

        import io
        from PIL import Image

        vectors = []
        item_ids = []
        seen_item_ids = set()
        group_ids = []
        metadatas = []
        failed_items = []
        warnings: List[Dict[str, Any]] = []
        thumbnails: List[Tuple[str, Any]] = []
        provider = None

        for upload, item_id, item_meta in zip(files, parsed_item_ids, parsed_metadatas):
            item_start = time.perf_counter()
            if item_id in seen_item_ids:
                err_msg = f"Duplicate item_id '{item_id}' in batch."
                failed_items.append({"item_id": item_id, "error": err_msg})
                emit_event(
                    "ingestion_item_failed",
                    count_as_request=False,
                    request_id=request_id,
                    collection_id=collection_id,
                    adapter_version=coll.adapter_version,
                    item_id=item_id,
                    error_type="duplicate_item_id",
                    error=err_msg,
                    result_count=0,
                    duration_ms=(time.perf_counter() - item_start) * 1000,
                )
                continue

            try:
                content = await upload.read()
                with Image.open(io.BytesIO(content)) as raw_img:
                    image = raw_img.convert("RGB")
                embedding_start = time.perf_counter()
                if provider is None:
                    provider = model_registry.get_embedding_provider(coll.embedding_model_id)
                vector = provider.embed_image(image)
                record_embedding_latency("image", provider.model_id, time.perf_counter() - embedding_start)
                merged_metadata = await enrich_item_metadata_best_effort(
                    coll=coll,
                    item_id=item_id,
                    image=image,
                    caller_metadata=item_meta,
                    request_id=request_id,
                    warnings=warnings,
                )
                seen_item_ids.add(item_id)
                vectors.append(vector)
                item_ids.append(item_id)
                group_ids.append(group_id)
                metadatas.append(merged_metadata)
                thumbnails.append((item_id, image))
            except ModelNotReadyError as exc:
                emit_event(
                    "ingestion_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    adapter_version=coll.adapter_version,
                    error_type="model_not_ready",
                    error=str(exc),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=503, detail=str(exc))
            except Exception as exc:
                failed_items.append({"item_id": item_id, "error": str(exc)})
                emit_event(
                    "ingestion_item_failed",
                    count_as_request=False,
                    request_id=request_id,
                    collection_id=collection_id,
                    adapter_version=coll.adapter_version,
                    item_id=item_id,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    result_count=0,
                    duration_ms=(time.perf_counter() - item_start) * 1000,
                )

        return _persist_ingested_batch(
            coll=coll,
            collection_id=collection_id,
            request_id=request_id,
            start=start,
            vectors=vectors,
            item_ids=item_ids,
            group_ids=group_ids,
            metadatas=metadatas,
            failed_items=failed_items,
            warnings=warnings,
            thumbnails=thumbnails,
        )


class IngestFromLinksRequest(BaseModel):
    links: Any
    group_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    item_id_prefix: Optional[str] = "web"


@app.post("/collections/{collection_id}/items/from-links", tags=["Collections"])
async def ingest_collection_from_links(collection_id: str, payload: IngestFromLinksRequest):
    """Ingest items by pasting Google Images, web page, data URI, or direct image links."""
    with track_request("rest", "ingest_from_links") as (request_id, start):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )

        links = parse_links_input(payload.links)
        if not links:
            raise HTTPException(status_code=400, detail="Provide at least one valid image or web link.")

        import httpx

        vectors = []
        item_ids = []
        group_ids = []
        metadatas = []
        failed_items = []
        warnings: List[Dict[str, Any]] = []
        thumbnails: List[Tuple[str, Any]] = []
        ingested_details: List[Dict[str, Any]] = []
        used_ids: set[str] = set()
        provider = None

        async with httpx.AsyncClient(headers=DEFAULT_BROWSER_HEADERS, follow_redirects=True) as http_client:
            for link in links:
                item_start = time.perf_counter()
                item_id = generate_item_id_from_url(
                    link,
                    prefix=payload.item_id_prefix or "web",
                    used_ids=used_ids,
                )
                while coll.get_item(item_id) is not None:
                    item_id = generate_item_id_from_url(
                        f"{link}#{len(used_ids)}",
                        prefix=payload.item_id_prefix or "web",
                        used_ids=used_ids,
                    )

                try:
                    embedding_start = time.perf_counter()
                    image, url_meta = await fetch_image_from_url(link, http_client)
                    caller_meta = merge_item_metadata(payload.metadata, url_meta)
                    if provider is None:
                        provider = model_registry.get_embedding_provider(coll.embedding_model_id)
                    vector = provider.embed_image(image)
                    record_embedding_latency("image", provider.model_id, time.perf_counter() - embedding_start)
                    merged_metadata = await enrich_item_metadata_best_effort(
                        coll=coll,
                        item_id=item_id,
                        image=image,
                        caller_metadata=caller_meta,
                        request_id=request_id,
                        warnings=warnings,
                    )
                    vectors.append(vector)
                    item_ids.append(item_id)
                    group_ids.append(payload.group_id.strip() if isinstance(payload.group_id, str) and payload.group_id.strip() else None)
                    metadatas.append(merged_metadata)
                    thumbnails.append((item_id, image))
                    ingested_details.append(
                        {
                            "item_id": item_id,
                            "source_domain": (merged_metadata or {}).get("source_domain"),
                            "page_title": (merged_metadata or {}).get("page_title"),
                        }
                    )
                except ModelNotReadyError as exc:
                    raise HTTPException(status_code=503, detail=str(exc))
                except Exception as exc:
                    failed_items.append({"item_id": item_id, "link": link, "error": str(exc)})
                    emit_event(
                        "ingestion_item_failed",
                        count_as_request=False,
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        item_id=item_id,
                        error_type=type(exc).__name__,
                        error=str(exc),
                        result_count=0,
                        duration_ms=(time.perf_counter() - item_start) * 1000,
                    )

        response = _persist_ingested_batch(
            coll=coll,
            collection_id=collection_id,
            request_id=request_id,
            start=start,
            vectors=vectors,
            item_ids=item_ids,
            group_ids=group_ids,
            metadatas=metadatas,
            failed_items=failed_items,
            warnings=warnings,
            thumbnails=thumbnails,
        )
        response["ingested_items"] = ingested_details
        return response

class UncertaintySampleRequest(BaseModel):
    sample_size: Optional[int] = 10
    k_clusters: Optional[int] = 5


@app.post("/collections/{collection_id}/active-learning/sample", tags=["Active Learning"])
def sample_uncertain_items(collection_id: str, payload: Optional[UncertaintySampleRequest] = None):
    with track_request("rest", "active_learning_sample") as (request_id, start):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            emit_event(
                "active_learning_sample_failed",
                request_id=request_id,
                collection_id=collection_id,
                error_type="collection_not_found",
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )
        sample_size = payload.sample_size if payload and payload.sample_size is not None else 10
        k_clusters = payload.k_clusters if payload and payload.k_clusters is not None else 5
        if sample_size < 0 or k_clusters <= 0:
            emit_event(
                "active_learning_sample_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="validation_error",
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(
                status_code=400,
                detail="sample_size must be >= 0 and k_clusters must be >= 1.",
            )

        try:
            samples = coll.sample_uncertainty(sample_size=sample_size, k_clusters=k_clusters)
        except Exception as exc:
            emit_event(
                "active_learning_sample_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type=type(exc).__name__,
                error=str(exc),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(status_code=500, detail=f"Uncertainty sampling failed: {exc}")

        emit_event(
            "active_learning_sampled",
            request_id=request_id,
            collection_id=collection_id,
            adapter_version=coll.adapter_version,
            result_count=len(samples),
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return {
            "status": "success",
            "collection_id": collection_id,
            "sample_size": len(samples),
            "samples": samples,
        }


class TrainingPair(BaseModel):
    item_id: str
    text: str


class FineTuneRequest(BaseModel):
    training_pairs: List[TrainingPair]
    epochs: Optional[int] = 10
    learning_rate: Optional[float] = 0.01


def _run_fine_tuning_background(
    request_id: str,
    collection_id: str,
    training_pairs: list,
    epochs: int,
    lr: float,
) -> None:
    with observability_context(request_id=request_id, interface="rest"):
        try:
            domain_adapter.run_collection_fine_tuning(
                collection_id=collection_id,
                training_pairs=training_pairs,
                epochs=epochs,
                lr=lr,
            )
        except Exception:
            # run_collection_fine_tuning already records failure events and metrics
            pass


@app.post("/collections/{collection_id}/active-learning/fine-tune", status_code=202, tags=["Active Learning"])
def fine_tune_collection(
    collection_id: str,
    payload: FineTuneRequest,
    background_tasks: BackgroundTasks,
):
    with track_request("rest", "fine_tune") as (request_id, start):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            elapsed = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_training_duration_seconds",
                elapsed,
                labels={"collection_id": collection_id, "status": "error"},
            )
            emit_event(
                "adapter_training_failed",
                request_id=request_id,
                collection_id=collection_id,
                error_type="collection_not_found",
                duration_ms=elapsed * 1000,
            )
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )
        if not payload.training_pairs:
            elapsed = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_training_duration_seconds",
                elapsed,
                labels={"collection_id": collection_id, "status": "error"},
            )
            emit_event(
                "adapter_training_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="empty_training_pairs",
                duration_ms=elapsed * 1000,
            )
            raise HTTPException(
                status_code=400,
                detail="Field 'training_pairs' cannot be empty.",
            )

        epochs = payload.epochs if payload.epochs is not None else 10
        lr = payload.learning_rate if payload.learning_rate is not None else 0.01
        if epochs <= 0 or lr <= 0:
            elapsed = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_training_duration_seconds",
                elapsed,
                labels={"collection_id": collection_id, "status": "error"},
            )
            emit_event(
                "adapter_training_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="validation_error",
                duration_ms=elapsed * 1000,
            )
            raise HTTPException(
                status_code=400,
                detail="Field 'epochs' and 'learning_rate' must be greater than 0.",
            )

        provider = model_registry.resolve_embedding_provider(coll.embedding_model_id)
        if not provider.supports_text:
            elapsed = time.perf_counter() - start
            observe_histogram(
                "vision_transfer_training_duration_seconds",
                elapsed,
                labels={"collection_id": collection_id, "status": "error"},
            )
            emit_event(
                "adapter_training_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="unsupported_modality",
                duration_ms=elapsed * 1000,
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Collection '{collection_id}' is bound to image-only embedding model "
                    f"'{coll.embedding_model_id}'; text embeddings are unsupported for fine-tuning."
                ),
            )

        background_tasks.add_task(
            _run_fine_tuning_background,
            request_id=request_id,
            collection_id=collection_id,
            training_pairs=[p.model_dump() for p in payload.training_pairs],
            epochs=epochs,
            lr=lr,
        )

        return {
            "status": "accepted",
            "collection_id": collection_id,
            "message": "Fine-tuning job accepted and scheduled in background.",
            "training_pairs_count": len(payload.training_pairs),
        }


@app.get("/collections/{collection_id}/active-learning/status", tags=["Active Learning"])
def get_active_learning_status(collection_id: str):
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_id}' not found.",
        )
    status_payload = domain_adapter.get_training_status(collection_id)
    status_payload["has_adapter"] = coll.has_adapter
    status_payload["adapter_version"] = coll.adapter_version
    return {"status": "success", **status_payload}




@app.post("/collections/{collection_id}/search", tags=["Search"])
async def search_collection(collection_id: str, request: Request):
    with track_request("rest", "search") as (request_id, req_start):
        coll = collection_manager.get_collection(collection_id)
        if coll is None:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                error_type="collection_not_found",
                result_count=0,
                duration_ms=(time.perf_counter() - req_start) * 1000,
            )
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_id}' not found.",
            )

        def _raise_search_bad_request(detail: str, error_type: str = "validation_error") -> None:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type=error_type,
                result_count=0,
                duration_ms=(time.perf_counter() - req_start) * 1000,
            )
            raise HTTPException(status_code=400, detail=detail)

        content_type = request.headers.get("content-type", "")
        query_text = None
        image_url = None
        file = None
        top_k = 5
        group_by = False
        filter_dict = None
        use_adapter = True

        if "application/json" in content_type:
            try:
                body = await request.json()
            except Exception as exc:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    adapter_version=coll.adapter_version,
                    error_type="invalid_json",
                    error=str(exc),
                    result_count=0,
                    duration_ms=(time.perf_counter() - req_start) * 1000,
                )
                raise HTTPException(status_code=400, detail="Invalid JSON request body.")
            if not isinstance(body, dict):
                _raise_search_bad_request("Request body must be a JSON object.")
            query_text = body.get("query_text")
            image_url = body.get("image_url")
            raw_top_k = body.get("top_k", 5)
            group_by = bool(body.get("group_by", False))
            filter_dict = body.get("filter")
            if "use_adapter" in body:
                use_adapter = bool(body.get("use_adapter"))
        elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
            form = await request.form()
            file = form.get("file")
            query_text = form.get("query_text")
            image_url = form.get("image_url")
            raw_top_k = form.get("top_k", 5)
            group_by = str(form.get("group_by", "false")).lower() in ("true", "1", "yes")
            if "use_adapter" in form:
                use_adapter = str(form.get("use_adapter", "true")).lower() in ("true", "1", "yes")
            raw_filter = form.get("filter")
            if isinstance(raw_filter, str) and raw_filter.strip():
                try:
                    filter_dict = json.loads(raw_filter)
                except Exception as exc:
                    emit_event(
                        "search_failed",
                        request_id=request_id,
                        collection_id=collection_id,
                        adapter_version=coll.adapter_version,
                        error_type="invalid_filter",
                        error=str(exc),
                        result_count=0,
                        duration_ms=(time.perf_counter() - req_start) * 1000,
                    )
                    raise HTTPException(status_code=400, detail="Field 'filter' must be valid JSON.")
            elif isinstance(raw_filter, dict):
                filter_dict = raw_filter
            elif raw_filter not in (None, ""):
                _raise_search_bad_request("Field 'filter' must be a JSON object.")
        else:
            _raise_search_bad_request(
                "Unsupported Media Type. Use application/json or multipart/form-data.",
                error_type="unsupported_media_type",
            )

        try:
            top_k = int(raw_top_k)
        except (TypeError, ValueError):
            _raise_search_bad_request("Field 'top_k' must be an integer >= 1.")
        if top_k < 1:
            _raise_search_bad_request("Field 'top_k' must be >= 1.")
        if filter_dict is not None and not isinstance(filter_dict, dict):
            _raise_search_bad_request("Field 'filter' must be a JSON object.")

        normalized_text = query_text.strip() if isinstance(query_text, str) else None
        normalized_image_url = image_url.strip() if isinstance(image_url, str) else None
        provided_inputs = sum(
            bool(x) for x in (file is not None, bool(normalized_text), bool(normalized_image_url))
        )
        if provided_inputs > 1:
            _raise_search_bad_request("Provide either 'file', 'image_url', or 'query_text', not multiple.")
        if file is not None:
            if not hasattr(file, "read"):
                _raise_search_bad_request("Field 'file' must be an uploaded image file.")
            modality = "image"
        elif normalized_image_url:
            modality = "image"
            image_url = normalized_image_url
        elif normalized_text:
            modality = "text"
            query_text = normalized_text
        else:
            _raise_search_bad_request(
                "Search requires either 'file' or 'query_text'.",
                error_type="missing_query",
            )

        provider = model_registry.resolve_embedding_provider(coll.embedding_model_id)
        if modality == "text" and not provider.supports_text:
            _raise_search_bad_request(
                (
                    f"Collection '{collection_id}' is bound to image-only embedding model "
                    f"'{coll.embedding_model_id}' and does not support text search."
                ),
                error_type="unsupported_modality",
            )

        if coll.total_items == 0:
            elapsed_s = time.perf_counter() - req_start
            observe_histogram(
                "vision_transfer_search_latency_seconds",
                elapsed_s,
                labels={"collection_id": collection_id, "modality": modality},
            )
            emit_event(
                "search_completed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality=modality,
                adapter_version=coll.adapter_version,
                result_count=0,
                total_results=0,
                duration_ms=elapsed_s * 1000,
            )
            return {
                "status": "success",
                "collection_id": collection_id,
                "query_modality": modality,
                "adapter_used": bool(use_adapter and coll.has_adapter),
                "adapter_version": coll.adapter_version,
                "latency_ms": round(elapsed_s * 1000, 2),
                "total_results": 0,
                "results": [],
            }

        start = time.perf_counter()
        if modality == "image":
            try:
                import io
                import httpx
                from PIL import Image
                if file is not None:
                    content = await file.read()
                    with Image.open(io.BytesIO(content)) as raw_img:
                        image = raw_img.convert("RGB")
                else:
                    async with httpx.AsyncClient(headers=DEFAULT_BROWSER_HEADERS, follow_redirects=True) as http_client:
                        image, _ = await fetch_image_from_url(image_url, http_client)
            except Exception as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality=modality,
                    adapter_version=coll.adapter_version,
                    error_type="image_decode_error",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

            try:
                emb_start = time.perf_counter()
                provider = model_registry.get_embedding_provider(coll.embedding_model_id)
                query_vector = provider.embed_image(image)
                record_embedding_latency("image", provider.model_id, time.perf_counter() - emb_start)
            except UnsupportedModalityError as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality=modality,
                    adapter_version=coll.adapter_version,
                    error_type="unsupported_modality",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=400, detail=str(e))
            except ModelNotReadyError as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality=modality,
                    adapter_version=coll.adapter_version,
                    error_type="model_not_ready",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=503, detail=str(e))
            except Exception as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality=modality,
                    adapter_version=coll.adapter_version,
                    error_type="embedding_error",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=500, detail=f"Failed to compute image embedding: {e}")
        else:
            try:
                emb_start = time.perf_counter()
                provider = model_registry.get_embedding_provider(coll.embedding_model_id)
                query_vector = provider.embed_text(query_text)
                record_embedding_latency("text", provider.model_id, time.perf_counter() - emb_start)
            except UnsupportedModalityError as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality=modality,
                    adapter_version=coll.adapter_version,
                    error_type="unsupported_modality",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=400, detail=str(e))
            except ModelNotReadyError as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality=modality,
                    adapter_version=coll.adapter_version,
                    error_type="model_not_ready",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=503, detail=str(e))
            except Exception as e:
                emit_event(
                    "search_failed",
                    request_id=request_id,
                    collection_id=collection_id,
                    query_modality=modality,
                    adapter_version=coll.adapter_version,
                    error_type="embedding_error",
                    error=str(e),
                    result_count=0,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
                raise HTTPException(status_code=500, detail=f"Failed to compute text embedding: {e}")

        try:
            results = coll.search(
                query_vector=query_vector,
                top_k=top_k,
                group_by=group_by,
                filter_dict=filter_dict,
                use_adapter=use_adapter,
            )
        except Exception as e:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                query_modality=modality,
                adapter_version=coll.adapter_version,
                error_type=type(e).__name__,
                error=str(e),
                result_count=0,
                duration_ms=(time.perf_counter() - start) * 1000,
            )
            raise HTTPException(status_code=500, detail=f"Search execution failed: {e}")
        elapsed_s = time.perf_counter() - start
        duration_ms = elapsed_s * 1000
        observe_histogram(
            "vision_transfer_search_latency_seconds",
            elapsed_s,
            labels={"collection_id": collection_id, "modality": modality},
        )
        emit_event(
            "search_completed",
            request_id=request_id,
            collection_id=collection_id,
            query_modality=modality,
            adapter_version=coll.adapter_version,
            result_count=len(results),
            total_results=len(results),
            duration_ms=duration_ms,
        )

        return {
            "status": "success",
            "collection_id": collection_id,
            "query_modality": modality,
            "adapter_used": bool(use_adapter and coll.has_adapter),
            "adapter_version": coll.adapter_version,
            "latency_ms": round(duration_ms, 2),
            "total_results": len(results),
            "results": results,
        }


# --- DEMO ENDPOINTS ---

class DemoSeedRequest(BaseModel):
    collection_id: str = "demo_catalog"
    dataset: str = "representative"
    embedding_model_id: Optional[str] = None
    vision_enricher_id: Optional[str] = None
    reset: bool = True


def _demo_asset_dirs() -> List[Path]:
    return [
        PROJECT_ROOT / "benchmarks" / "representative-v1" / "images",
        PROJECT_ROOT / "ci" / "fixtures" / "images",
    ]


def _load_demo_training_pairs() -> List[Dict[str, str]]:
    pairs_path = PROJECT_ROOT / "benchmarks" / "representative-v1" / "training-pairs.json"
    if not pairs_path.is_file():
        return []
    try:
        payload = json.loads(pairs_path.read_text(encoding="utf-8"))
        return [
            {"item_id": p["item_id"], "text": p["text"]}
            for p in payload.get("training_pairs", [])
            if p.get("item_id") and p.get("text")
        ]
    except Exception:
        return []


@app.get("/demo/assets", tags=["Demo"])
def list_demo_assets():
    assets = []
    seen = set()
    for base_dir in _demo_asset_dirs():
        if not base_dir.is_dir():
            continue
        for img_file in sorted(base_dir.iterdir()):
            if not img_file.is_file() or img_file.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                continue
            if img_file.name in seen:
                continue
            # Expose query images + smoke images for visual search playground
            if img_file.name.startswith("q_") or base_dir == PROJECT_ROOT / "ci" / "fixtures" / "images":
                seen.add(img_file.name)
                label = (
                    img_file.stem.replace("q_test_img_", "")
                    .replace("_", " ")
                    .strip()
                    .title()
                )
                assets.append(
                    {
                        "filename": img_file.name,
                        "label": label,
                        "url": f"/demo/assets/{img_file.name}",
                    }
                )

    return {
        "status": "success",
        "query_images": assets,
        "suggested_queries": [
            {"text": "blue running shoe", "filter": None},
            {"text": "emerald tote handbag", "filter": {"category": "bags"}},
            {"text": "orange ceramic coffee mug", "filter": {"price": {"$lte": 40}}},
            {"text": "footwear under 140", "filter": {"category": "footwear", "price": {"$lte": 140}}},
            {"text": "purple desk lamp", "filter": {"in_stock": True}},
        ],
        "suggested_training_pairs": _load_demo_training_pairs(),
    }


@app.get("/demo/assets/{asset_name}", tags=["Demo"])
def get_demo_asset(asset_name: str):
    safe_name = Path(asset_name).name
    if safe_name != asset_name or safe_name.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid asset name.")
    for base_dir in _demo_asset_dirs():
        candidate = (base_dir / safe_name).resolve()
        try:
            candidate.relative_to(base_dir.resolve())
        except ValueError:
            continue
        if candidate.is_file():
            return FileResponse(str(candidate))
    raise HTTPException(status_code=404, detail=f"Demo asset '{asset_name}' not found.")


@app.post("/demo/seed", tags=["Demo"])
async def seed_demo_collection(payload: DemoSeedRequest):
    """One-click seeding of a built-in catalog dataset into a live collection with thumbnails."""
    with track_request("rest", "demo_seed") as (request_id, start):
        dataset = payload.dataset.strip().lower()
        if dataset == "representative":
            manifest_path = PROJECT_ROOT / "benchmarks" / "representative-v1" / "benchmark.json"
            description = "Representative multi-category visual catalog (footwear, bags, home)"
        elif dataset == "smoke":
            manifest_path = PROJECT_ROOT / "ci" / "fixtures" / "smoke-manifest.json"
            description = "Fast deterministic color fixture catalog (3 items)"
        else:
            raise HTTPException(
                status_code=400,
                detail="Field 'dataset' must be 'representative' or 'smoke'.",
            )

        if not manifest_path.is_file():
            raise HTTPException(status_code=404, detail=f"Demo dataset file missing: {manifest_path.name}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_dir = manifest_path.parent

        existing = collection_manager.get_collection(payload.collection_id)
        if existing is not None:
            if payload.reset:
                collection_manager.delete_collection(payload.collection_id)
            elif payload.embedding_model_id and payload.embedding_model_id != existing.embedding_model_id:
                raise HTTPException(
                    status_code=409,
                    detail=f"Collection '{payload.collection_id}' already exists with model '{existing.embedding_model_id}'.",
                )

        if collection_manager.get_collection(payload.collection_id) is None:
            try:
                coll = collection_manager.create_collection(
                    collection_id=payload.collection_id,
                    description=description,
                    metadata={"demo_dataset": dataset},
                    embedding_model_id=payload.embedding_model_id,
                    vision_enricher_id=payload.vision_enricher_id,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        else:
            coll = collection_manager.get_collection(payload.collection_id)

        from PIL import Image

        vectors = []
        item_ids = []
        group_ids = []
        metadatas = []
        failed_items = []
        warnings: List[Dict[str, Any]] = []
        thumbnails: List[Tuple[str, Any]] = []

        try:
            provider = model_registry.get_embedding_provider(coll.embedding_model_id)
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        for entry in manifest.get("items", []):
            item_id = entry.get("item_id")
            if not item_id:
                continue
            if coll.get_item(item_id) is not None:
                continue
            raw_img_path = entry.get("image_path")
            if not raw_img_path:
                continue
            resolved_img = (manifest_dir / raw_img_path).resolve()
            if not resolved_img.is_file():
                failed_items.append({"item_id": item_id, "error": f"Image not found: {raw_img_path}"})
                continue
            try:
                with Image.open(resolved_img) as raw_img:
                    image = raw_img.convert("RGB")
                emb_start = time.perf_counter()
                vector = provider.embed_image(image)
                record_embedding_latency("image", provider.model_id, time.perf_counter() - emb_start)
                caller_meta = dict(entry.get("metadata") or {})
                if entry.get("split"):
                    caller_meta.setdefault("split", entry["split"])
                merged_metadata = await enrich_item_metadata_best_effort(
                    coll=coll,
                    item_id=item_id,
                    image=image,
                    caller_metadata=caller_meta,
                    request_id=request_id,
                    warnings=warnings,
                )
                vectors.append(vector)
                item_ids.append(item_id)
                group_ids.append(entry.get("group_id"))
                metadatas.append(merged_metadata)
                thumbnails.append((item_id, image))
            except Exception as exc:
                failed_items.append({"item_id": item_id, "error": str(exc)})

        result = _persist_ingested_batch(
            coll=coll,
            collection_id=payload.collection_id,
            request_id=request_id,
            start=start,
            vectors=vectors,
            item_ids=item_ids,
            group_ids=group_ids,
            metadatas=metadatas,
            failed_items=failed_items,
            warnings=warnings,
            thumbnails=thumbnails,
        )
        result["dataset"] = dataset
        result["embedding_model_id"] = coll.embedding_model_id
        result["suggested_training_pairs"] = _load_demo_training_pairs() if dataset == "representative" else []
        return result


# --- SYSTEM, OBSERVABILITY & EVALUATION ENDPOINTS ---

_eval_lock = threading.Lock()
_eval_state: Dict[str, Any] = {
    "status": "idle",
    "mode": None,
    "started_at": None,
    "completed_at": None,
    "result": None,
    "error": None,
}


class EvaluationRunRequest(BaseModel):
    mode: str = "smoke"
    split: str = "test"
    use_adapter: bool = False


def _format_labels_dict(label_key: tuple) -> Dict[str, str]:
    return {k: v for k, v in label_key}


@app.get("/observability/summary", tags=["System"])
def observability_summary(limit: int = Query(default=40, ge=1, le=200)):
    registry = get_metrics_registry()
    counters: List[Dict[str, Any]] = []
    gauges: List[Dict[str, Any]] = []
    histograms: List[Dict[str, Any]] = []

    for name, spec in registry.items():
        mtype = spec.get("type")
        for label_key, val in spec.get("series", {}).items():
            labels = _format_labels_dict(label_key)
            if mtype == "counter":
                counters.append({"name": name, "labels": labels, "value": val})
            elif mtype == "gauge":
                gauges.append({"name": name, "labels": labels, "value": val})
            elif mtype == "histogram" and isinstance(val, dict):
                count = int(val.get("count", 0))
                total_sum = float(val.get("sum", 0.0))
                histograms.append(
                    {
                        "name": name,
                        "labels": labels,
                        "count": count,
                        "sum_seconds": round(total_sum, 4),
                        "avg_ms": round((total_sum / count) * 1000, 2) if count > 0 else 0.0,
                    }
                )

    events = list(reversed(get_recent_events()))[:limit]
    return {
        "status": "success",
        "counters": counters,
        "gauges": gauges,
        "histograms": histograms,
        "events": events,
    }


def _run_evaluation_worker(mode: str, split: str, use_adapter: bool) -> None:
    try:
        if mode == "smoke":
            from service.evaluator import run_manifest_evaluation
            from service.quality_gate import build_quality_gate_artifact

            manifest_path = PROJECT_ROOT / "ci" / "fixtures" / "smoke-manifest.json"
            expected_path = PROJECT_ROOT / "ci" / "fixtures" / "fast-evaluation.json"
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            evaluation = run_manifest_evaluation(
                manifest_path=manifest_path,
                use_adapter=use_adapter,
            )
            gate_artifact = build_quality_gate_artifact(
                evaluation=evaluation,
                expected=expected,
            )
            payload = {
                "mode": "smoke",
                "evaluation": evaluation,
                "gate": gate_artifact["gate"],
                "identifiers": gate_artifact["identifiers"],
            }
        else:
            from service.benchmark import build_benchmark_run_record
            from service.evaluator import run_benchmark_evaluation

            benchmark_path = PROJECT_ROOT / "benchmarks" / "representative-v1" / "benchmark.json"
            evaluation = run_benchmark_evaluation(
                benchmark_path=benchmark_path,
                split=split,
                use_adapter=use_adapter,
                ci_safe_mode=True,
            )
            run_record = build_benchmark_run_record(
                evaluation,
                adapter_version="none" if not use_adapter else "default",
                split=split,
            )
            payload = {
                "mode": "benchmark",
                "evaluation": evaluation,
                "run_record": run_record,
            }

        with _eval_lock:
            _eval_state["status"] = "completed"
            _eval_state["completed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _eval_state["result"] = payload
            _eval_state["error"] = None
    except Exception as exc:
        with _eval_lock:
            _eval_state["status"] = "failed"
            _eval_state["completed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _eval_state["error"] = str(exc)


@app.get("/evaluation/status", tags=["System"])
def get_evaluation_status():
    with _eval_lock:
        return {"status_code": "success", **dict(_eval_state)}


@app.post("/evaluation/run", status_code=202, tags=["System"])
def trigger_evaluation_run(payload: EvaluationRunRequest):
    mode = payload.mode.strip().lower()
    if mode not in ("smoke", "benchmark"):
        raise HTTPException(status_code=400, detail="Field 'mode' must be 'smoke' or 'benchmark'.")
    with _eval_lock:
        if _eval_state["status"] == "running":
            return {"status": "running", **_eval_state}
        _eval_state["status"] = "running"
        _eval_state["mode"] = mode
        _eval_state["started_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _eval_state["completed_at"] = None
        _eval_state["result"] = None
        _eval_state["error"] = None

    thread = threading.Thread(
        target=_run_evaluation_worker,
        args=(mode, payload.split, payload.use_adapter),
        daemon=True,
    )
    thread.start()
    with _eval_lock:
        return {"status": "accepted", **dict(_eval_state)}


@app.get("/", include_in_schema=False)
def serve_ui_root():
    index_file = UI_DIR / "index.html"
    if not index_file.is_file():
        return PlainTextResponse("Vision Transfer UI not found. Swagger docs available at /docs.")
    return FileResponse(str(index_file), media_type="text/html")


@app.get("/models", tags=["System"])
def list_models():
    with track_request("rest", "list_models"):
        return {
            "status": "success",
            "default_embedding_model": model_registry.default_model_id,
            "models": model_registry.list_models(),
        }


@app.get("/metrics", tags=["System"])
def metrics():
    return PlainTextResponse(
        render_prometheus_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/health", tags=["System"])
def health_check():
    collections = collection_manager.list_collections()
    items_indexed = sum(int(c.get("total_items", 0)) for c in collections)
    return {
        "status": "healthy",
        "device": engine.device,
        "model_ready": bool(getattr(engine, "ready", False)),
        "model_version": engine.model_name,
        "collections_count": len(collections),
        "items_indexed": items_indexed,
    }
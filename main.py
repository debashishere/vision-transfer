import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from core.collection_manager import CollectionModelConflictError, collection_manager
from core.enrichment import enrich_item_metadata_best_effort
from core.engine import ModelNotReadyError, engine
from core.model_registry import UnsupportedModalityError, model_registry
from core.observability import (
    emit_event,
    observability_context,
    observe_histogram,
    record_embedding_latency,
    render_prometheus_metrics,
    track_request,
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
        {"name": "System", "description": "Service health and training controls."},
    ],
)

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
        provider = None

        async with httpx.AsyncClient() as http_client:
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
                    if item.image_path:
                        with Image.open(item.image_path) as raw_img:
                            image = raw_img.convert("RGB")
                    else:
                        response = await http_client.get(item.image_url, timeout=15.0)
                        response.raise_for_status()
                        with Image.open(io.BytesIO(response.content)) as raw_img:
                            image = raw_img.convert("RGB")

                    if provider is None:
                        provider = model_registry.get_embedding_provider(coll.embedding_model_id)
                    vector = provider.embed_image(image)
                    record_embedding_latency("image", provider.model_id, time.perf_counter() - embedding_start)
                    merged_metadata = await enrich_item_metadata_best_effort(
                        coll=coll,
                        item_id=item.item_id,
                        image=image,
                        caller_metadata=item.metadata,
                        request_id=request_id,
                        warnings=warnings,
                    )
                    seen_item_ids.add(item.item_id)
                    vectors.append(vector)
                    item_ids.append(item.item_id)
                    group_ids.append(item.group_id)
                    metadatas.append(merged_metadata)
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
        )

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
        file = None
        top_k = 5
        group_by = False
        filter_dict = None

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
            raw_top_k = body.get("top_k", 5)
            group_by = bool(body.get("group_by", False))
            filter_dict = body.get("filter")
        elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
            form = await request.form()
            file = form.get("file")
            query_text = form.get("query_text")
            raw_top_k = form.get("top_k", 5)
            group_by = str(form.get("group_by", "false")).lower() in ("true", "1", "yes")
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
        if file is not None and normalized_text:
            _raise_search_bad_request("Provide either 'file' or 'query_text', not both.")
        if file is not None:
            if not hasattr(file, "read"):
                _raise_search_bad_request("Field 'file' must be an uploaded image file.")
            modality = "image"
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
                "total_results": 0,
                "results": [],
            }

        start = time.perf_counter()
        if modality == "image":
            try:
                import io
                from PIL import Image
                content = await file.read()
                with Image.open(io.BytesIO(content)) as raw_img:
                    image = raw_img.convert("RGB")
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
            "total_results": len(results),
            "results": results,
        }


# --- SYSTEM ENDPOINTS ---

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
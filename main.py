import json
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from core.collection_manager import collection_manager
from core.engine import ModelNotReadyError, engine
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
            )
            return {
                "status": "success",
                "collection_id": coll.collection_id,
                "message": "Collection created successfully.",
            }
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

@app.get("/collections", tags=["Collections"])
def list_collections():
    return {
        "status": "success",
        "collections": collection_manager.list_collections(),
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
        import numpy as np
        from PIL import Image

        vectors = []
        item_ids = []
        seen_item_ids = set()
        group_ids = []
        metadatas = []
        failed_items = []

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

                    vector = engine.get_embedding(image)
                    record_embedding_latency("image", engine.model_name, time.perf_counter() - embedding_start)
                    seen_item_ids.add(item.item_id)
                    vectors.append(vector)
                    item_ids.append(item.item_id)
                    group_ids.append(item.group_id)
                    metadatas.append(item.metadata)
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
        }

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
                raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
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
                raise HTTPException(status_code=400, detail="Field 'filter' must be a JSON object.")
        else:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="unsupported_media_type",
                result_count=0,
                duration_ms=(time.perf_counter() - req_start) * 1000,
            )
            raise HTTPException(
                status_code=400,
                detail="Unsupported Media Type. Use application/json or multipart/form-data.",
            )

        try:
            top_k = int(raw_top_k)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Field 'top_k' must be an integer >= 1.")
        if top_k < 1:
            raise HTTPException(status_code=400, detail="Field 'top_k' must be >= 1.")
        if filter_dict is not None and not isinstance(filter_dict, dict):
            raise HTTPException(status_code=400, detail="Field 'filter' must be a JSON object.")

        normalized_text = query_text.strip() if isinstance(query_text, str) else None
        if file is not None and normalized_text:
            raise HTTPException(
                status_code=400,
                detail="Provide either 'file' or 'query_text', not both.",
            )
        if file is not None:
            if not hasattr(file, "read"):
                raise HTTPException(status_code=400, detail="Field 'file' must be an uploaded image file.")
            modality = "image"
        elif normalized_text:
            modality = "text"
            query_text = normalized_text
        else:
            emit_event(
                "search_failed",
                request_id=request_id,
                collection_id=collection_id,
                adapter_version=coll.adapter_version,
                error_type="missing_query",
                result_count=0,
                duration_ms=(time.perf_counter() - req_start) * 1000,
            )
            raise HTTPException(
                status_code=400,
                detail="Search requires either 'file' or 'query_text'.",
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
                query_vector = engine.get_embedding(image)
                record_embedding_latency("image", engine.model_name, time.perf_counter() - emb_start)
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
                query_vector = engine.get_text_embedding(query_text)
                record_embedding_latency("text", engine.model_name, time.perf_counter() - emb_start)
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
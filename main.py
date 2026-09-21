import torch
from contextlib import asynccontextmanager
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from core.collection_manager import collection_manager
from core.engine import engine
from service import domain_adapter, recommender, transflow_trainer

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
    version="1.0.0",
    lifespan=lifespan
)

# --- COLLECTION ENDPOINTS ---

class CreateCollectionRequest(BaseModel):
    collection_id: str
    description: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

@app.post("/collections", status_code=201)
def create_collection(payload: CreateCollectionRequest):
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

@app.get("/collections")
def list_collections():
    return {
        "status": "success",
        "collections": collection_manager.list_collections(),
    }

@app.delete("/collections/{collection_id}")
def delete_collection(collection_id: str):
    deleted = collection_manager.delete_collection(collection_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_id}' not found.",
        )
    return {
        "status": "success",
        "collection_id": collection_id,
        "message": "Collection deleted successfully.",
    }

class UncertaintySampleRequest(BaseModel):
    sample_size: Optional[int] = 10
    k_clusters: Optional[int] = 5


@app.post("/collections/{collection_id}/active-learning/sample")
def sample_uncertain_items(collection_id: str, payload: Optional[UncertaintySampleRequest] = None):
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_id}' not found.",
        )
    sample_size = payload.sample_size if payload and payload.sample_size is not None else 10
    k_clusters = payload.k_clusters if payload and payload.k_clusters is not None else 5

    samples = coll.sample_uncertainty(sample_size=sample_size, k_clusters=k_clusters)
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


@app.post("/collections/{collection_id}/active-learning/fine-tune", status_code=202)
def fine_tune_collection(
    collection_id: str,
    payload: FineTuneRequest,
    background_tasks: BackgroundTasks,
):
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_id}' not found.",
        )
    if not payload.training_pairs:
        raise HTTPException(
            status_code=400,
            detail="Field 'training_pairs' cannot be empty.",
        )

    background_tasks.add_task(
        domain_adapter.run_collection_fine_tuning,
        collection_id=collection_id,
        training_pairs=[p.model_dump() for p in payload.training_pairs],
        epochs=payload.epochs or 10,
        lr=payload.learning_rate or 0.01,
    )

    return {
        "status": "accepted",
        "collection_id": collection_id,
        "message": "Fine-tuning job accepted and scheduled in background.",
        "training_pairs_count": len(payload.training_pairs),
    }




@app.post("/collections/{collection_id}/search")
async def search_collection(collection_id: str, request: Request):
    coll = collection_manager.get_collection(collection_id)
    if coll is None:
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
        body = await request.json()
        query_text = body.get("query_text")
        top_k = int(body.get("top_k", 5))
        group_by = bool(body.get("group_by", False))
        filter_dict = body.get("filter")
    elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        file = form.get("file")
        query_text = form.get("query_text")
        top_k = int(form.get("top_k", 5))
        group_by = str(form.get("group_by", "false")).lower() in ("true", "1", "yes")
        raw_filter = form.get("filter")
        if isinstance(raw_filter, str):
            try:
                import json
                filter_dict = json.loads(raw_filter)
            except Exception:
                filter_dict = None
        elif isinstance(raw_filter, dict):
            filter_dict = raw_filter
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported Media Type. Use application/json or multipart/form-data.",
        )

    if file is not None:
        modality = "image"
    elif query_text:
        modality = "text"
    else:
        raise HTTPException(
            status_code=400,
            detail="Search requires either 'file' or 'query_text'.",
        )

    if coll.total_items == 0:
        return {
            "status": "success",
            "collection_id": collection_id,
            "query_modality": modality,
            "total_results": 0,
            "results": [],
        }

    if modality == "image":
        try:
            import io
            from PIL import Image
            content = await file.read()
            image = Image.open(io.BytesIO(content)).convert("RGB")
            query_vector = engine.get_embedding(image)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")
    else:
        try:
            query_vector = engine.get_text_embedding(query_text)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to compute text embedding: {e}")

    results = coll.search(
        query_vector=query_vector,
        top_k=top_k,
        group_by=group_by,
        filter_dict=filter_dict,
    )

    return {
        "status": "success",
        "collection_id": collection_id,
        "query_modality": modality,
        "total_results": len(results),
        "results": results,
    }


# --- ENDPOINTS ---

@app.post("/gallery/add")
def add_to_gallery(
    artist_id: str = Form(...),
    files: list[UploadFile] = File(...)
):
    """
    Ingests artwork images for a specific artist into the FAISS vector database.
    """
    temp_dir = tempfile.mkdtemp()
    saved_paths = []
    
    try:
        for file in files:
            file_path = os.path.join(temp_dir, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_paths.append(file_path)
            
        recommender.add_artworks_to_gallery(artist_id, saved_paths)
        return {"status": "success", "message": f"Added {len(saved_paths)} artworks for {artist_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temp files
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.post("/recommend")
def recommend_artists(file: UploadFile = File(...), top_k: int = 3):
    """
    Accepts an inspiration image, returns top K matching Artist IDs.
    This is what your Commission Request flow calls.
    """
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    try:
        with open(temp_file.name, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        matches = recommender.find_similar_artists(temp_file.name, top_k=top_k)
        
        if not matches:
            return {"status": "empty", "message": "Gallery is empty. Add artworks first.", "artists": []}
            
        return {"status": "success", "artists": matches}
    finally:
        os.unlink(temp_file.name)

@app.post("/train/transflow")
def trigger_training(background_tasks: BackgroundTasks):
    """
    Triggers the Active Learning loop in the background.
    In a real app, you would pass unlabelled image IDs from your DB here.
    """
    # Mocking unlabelled data for demonstration
    # In reality, you'd query your DB for Artworks awaiting review
    mock_unlabelled_paths = [] 
    
    if not mock_unlabelled_paths:
        return {"status": "info", "message": "No unlabelled images in queue. Add logic to fetch from DB."}
    
    # Offload to background task so API doesn't hang
    background_tasks.add_task(transflow_trainer.run_transflow_iteration, mock_unlabelled_paths)
    return {"status": "accepted", "message": "Transflow training started in background."}

@app.get("/health")
def health_check():
    return {
        "status": "healthy", 
        "device": engine.device, 
        "artworks_indexed": engine.index.ntotal
    }
from core.engine import engine
from PIL import Image
import numpy as np

def add_artworks_to_gallery(artist_id: str, image_paths: list):
    """Processes images and adds them to the FAISS index."""
    for path in image_paths:
        try:
            image = Image.open(path).convert("RGB")
            embedding = engine.get_embedding(image)
            
            # FAISS requires a 2D array: [[0.1, 0.2, ...]]
            engine.index.add(np.array([embedding]))
            engine.artist_mapping.append(artist_id)
        except Exception as e:
            print(f"Failed to process image {path}: {e}")

def find_similar_artists(inspiration_image_path: str, top_k: int = 3) -> list:
    """Searches the FAISS index and returns unique artist IDs."""
    if engine.index.ntotal == 0:
        return []
        
    image = Image.open(inspiration_image_path).convert("RGB")
    query_embedding = engine.get_embedding(image)
    
    # Search FAISS
    distances, indices = engine.index.search(np.array([query_embedding]), top_k * 3) # Over-fetch to ensure uniqueness
    
    # Deduplicate artists (an artist might have multiple matching artworks)
    unique_artists = []
    seen = set()
    for idx in indices[0]:
        if idx == -1: continue # FAISS returns -1 if index is empty
        artist_id = engine.artist_mapping[idx]
        if artist_id not in seen:
            unique_artists.append(artist_id)
            seen.add(artist_id)
            
        if len(unique_artists) == top_k:
            break
            
    return unique_artists
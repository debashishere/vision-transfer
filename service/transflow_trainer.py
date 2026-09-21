from core.engine import engine
from PIL import Image
from sklearn.cluster import KMeans
import numpy as np
import torch

def run_transflow_iteration(unlabelled_image_paths: list, sample_size: int = 10):
    """
    1. Finds the most 'confusing' images.
    2. Simulates an admin labeling them.
    3. Fine-tunes the CLIP model.
    """
    if len(unlabelled_image_paths) < sample_size:
        sample_size = len(unlabelled_image_paths)

    print(f"🔄 Starting Transflow Iteration with {sample_size} samples...")
    
    # 1. Extract embeddings
    embeddings = []
    valid_paths = []
    for path in unlabelled_image_paths:
        try:
            image = Image.open(path).convert("RGB")
            emb = engine.get_embedding(image)
            embeddings.append(emb)
            valid_paths.append(path)
        except: pass

    # 2. Uncertainty Sampling via Clustering (Boundary cases)
    k = min(sample_size, len(valid_paths))
    if k == 0: return
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto').fit(embeddings)
    distances = kmeans.transform(embeddings)
    min_distances = np.min(distances, axis=1)
    
    # Get indices of images closest to cluster boundaries
    uncertain_indices = np.argsort(min_distances)[-sample_size:]
    uncertain_paths = [valid_paths[i] for i in uncertain_indices]
    
    # 3. Human-in-the-Loop Simulation (In production, this hits an Admin Queue DB)
    labelled_data = []
    for path in uncertain_paths:
        # Simulating an admin typing: "A custom piece of artwork"
        labelled_data.append((path, "A custom piece of artwork matching the platform style"))
    
    # 4. Fine-Tuning
    _fine_tune(labelled_data)
    print("✅ Transflow Iteration Complete.")

def _fine_tune(labelled_data):
    """Fine-tunes the model on the new high-value data."""
    engine.model.train()
    optimizer = torch.optim.Adam(engine.model.parameters(), lr=5e-6)
    loss_fn = torch.nn.CrossEntropyLoss()
    
    images = [Image.open(item[0]).convert("RGB") for item in labelled_data]
    texts = [item[1] for item in labelled_data]
    
    inputs = engine.processor(text=texts, images=images, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(engine.device) for k, v in inputs.items()}
    
    outputs = engine.model(**inputs)
    logits = outputs.logits_per_image
    ground_truth = torch.arange(len(images), dtype=torch.long, device=engine.device)
    
    loss = loss_fn(logits, ground_truth)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    engine.model.eval()
    print(f"   -> Model updated. Loss: {loss.item():.4f}")
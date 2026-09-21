import torch
from transformers import CLIPProcessor, CLIPModel
import faiss
import os

class ArsenalEngine:
    def __init__(self):
        self.model_name = "openai/clip-vit-base-patch32"
        self.model = None
        self.processor = None
        self.device = "cpu"
        self.index = None
        self.artist_mapping = [] # Maps FAISS index ID -> artist_id
        self.dimension = 512     # CLIP ViT-B/32 outputs 512-dimensional vectors

    def initialize(self):
        """Called once on startup."""
        print(f"Loading CLIP model: {self.model_name}...")
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.model = CLIPModel.from_pretrained(self.model_name)
        
        # 🚀 M4 / Apple Silicon Optimization
        if torch.backends.mps.is_available():
            self.device = "mps"
            print("🚀 Detected Apple Silicon (MPS). Using GPU.")
        elif torch.cuda.is_available():
            self.device = "cuda"
            print("🚀 Detected NVIDIA CUDA. Using GPU.")
        else:
            print("⚠️ No GPU detected. Falling back to CPU.")

        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Initialize FAISS index (Inner Product works perfectly with normalized vectors)
        self.index = faiss.IndexFlatIP(self.dimension)
        print("✅ Arsenal Engine ready.")

    def get_embedding(self, image):
        """Takes a PIL Image, returns a normalized numpy vector."""
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            embedding = self.model.get_image_features(**inputs)
            
        # Move to CPU, convert to numpy, normalize (2D), and flatten
        embedding = embedding.cpu().numpy()
        faiss.normalize_L2(embedding) 
        return embedding.flatten()

    def get_text_embedding(self, text: str):
        """Takes a text string, returns a normalized numpy vector."""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            embedding = self.model.get_text_features(**inputs)
            
        embedding = embedding.cpu().numpy()
        faiss.normalize_L2(embedding)
        return embedding.flatten()

# Global Singleton
engine = ArsenalEngine()
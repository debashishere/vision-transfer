import os
import time
import faiss
import torch
from transformers import CLIPProcessor, CLIPModel

from core.observability import emit_event, observe_histogram, set_gauge


def _feature_tensor(features):
    if torch.is_tensor(features):
        return features
    if hasattr(features, "pooler_output"):
        return features.pooler_output
    if isinstance(features, (tuple, list)) and features:
        return features[0]
    raise TypeError(f"Unsupported CLIP feature output: {type(features).__name__}")


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before the embedding model is loaded."""


class InferenceEngine:
    """Shared CLIP inference engine. Singleton — used by REST and MCP interfaces."""

    def __init__(self):
        self.model_name = "openai/clip-vit-base-patch32"
        self.model = None
        self.processor = None
        self.device = "cpu"
        self.dimension = 512     # CLIP ViT-B/32 outputs 512-dimensional vectors
        self.ready = False
        set_gauge(
            "vision_transfer_model_readiness",
            0.0,
            labels={"model_version": self.model_name},
        )

    def _ensure_ready(self) -> None:
        if self.model is None or self.processor is None:
            raise ModelNotReadyError(
                f"Embedding model '{self.model_name}' is not initialized."
            )

    def initialize(self):
        """Called once on startup."""
        start = time.perf_counter()
        print(f"Loading CLIP model: {self.model_name}...")
        try:
            processor = CLIPProcessor.from_pretrained(self.model_name)
            model = CLIPModel.from_pretrained(self.model_name)

            # Hardware detection: MPS (Apple Silicon) → CUDA (NVIDIA) → CPU fallback
            target_device = "cpu"
            if torch.backends.mps.is_available():
                target_device = "mps"
                print("🚀 Detected Apple Silicon (MPS). Using GPU.")
            elif torch.cuda.is_available():
                target_device = "cuda"
                print("🚀 Detected NVIDIA CUDA. Using GPU.")
            else:
                print("⚠️ No GPU detected. Falling back to CPU.")

            try:
                model.to(target_device)
                self.device = target_device
            except Exception as gpu_exc:
                if target_device == "cpu":
                    raise
                print(f"⚠️ Failed to move model to {target_device} ({gpu_exc}); falling back to CPU.")
                model.to("cpu")
                self.device = "cpu"

            model.eval()
            for param in model.parameters():
                param.requires_grad = False

            self.processor = processor
            self.model = model
            self.ready = True
            elapsed = time.perf_counter() - start
            set_gauge(
                "vision_transfer_model_readiness",
                1.0,
                labels={"model_version": self.model_name},
            )
            observe_histogram(
                "vision_transfer_model_load_duration_seconds",
                elapsed,
                labels={"model_version": self.model_name, "status": "success"},
            )
            emit_event(
                "model_loaded",
                count_as_request=False,
                model_version=self.model_name,
                device=self.device,
                duration_ms=elapsed * 1000,
            )
            print("✅ Inference Engine ready.")
        except Exception as exc:
            self.processor = None
            self.model = None
            self.device = "cpu"
            self.ready = False
            elapsed = time.perf_counter() - start
            set_gauge(
                "vision_transfer_model_readiness",
                0.0,
                labels={"model_version": self.model_name},
            )
            observe_histogram(
                "vision_transfer_model_load_duration_seconds",
                elapsed,
                labels={"model_version": self.model_name, "status": "error"},
            )
            emit_event(
                "model_load_failed",
                count_as_request=False,
                model_version=self.model_name,
                error_type=type(exc).__name__,
                error=str(exc),
                duration_ms=elapsed * 1000,
            )
            raise

    def get_embedding(self, image):
        """Takes a PIL Image, returns a normalized numpy vector."""
        self._ensure_ready()
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            embedding = _feature_tensor(self.model.get_image_features(**inputs))

        # Move to CPU, convert to numpy, normalize (2D), and flatten
        embedding = embedding.cpu().numpy()
        faiss.normalize_L2(embedding)
        return embedding.flatten()

    def get_text_embedding(self, text: str):
        """Takes a text string, returns a normalized numpy vector."""
        self._ensure_ready()
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            embedding = _feature_tensor(self.model.get_text_features(**inputs))

        embedding = embedding.cpu().numpy()
        faiss.normalize_L2(embedding)
        return embedding.flatten()


# Global Singleton
engine = InferenceEngine()
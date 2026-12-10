import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from core.model_registry import EmbeddingProvider, ModelRegistry, model_registry
from core.observability import emit_event, observe_histogram, set_gauge


def _select_and_move_device(model: Any) -> str:
    target_device = "cpu"
    if torch.backends.mps.is_available():
        target_device = "mps"
    elif torch.cuda.is_available():
        target_device = "cuda"

    try:
        model.to(target_device)
        return target_device
    except Exception:
        if target_device == "cpu":
            raise
        model.to("cpu")
        return "cpu"


def _extract_feature_tensor(features: Any) -> torch.Tensor:
    if torch.is_tensor(features):
        return features
    if hasattr(features, "pooler_output") and features.pooler_output is not None:
        return features.pooler_output
    if hasattr(features, "last_hidden_state") and features.last_hidden_state is not None:
        return features.last_hidden_state[:, 0]
    if isinstance(features, (tuple, list)) and features:
        return features[0]
    raise TypeError(f"Unsupported model feature output: {type(features).__name__}")


def _to_normalized_vector(features: torch.Tensor) -> np.ndarray:
    arr = np.ascontiguousarray(features.detach().cpu().numpy(), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    faiss.normalize_L2(arr)
    return arr.flatten()


class _BaseHuggingFaceProvider(EmbeddingProvider):
    """Shared lifecycle, device placement, and L2-normalization for Hugging Face providers."""

    def __init__(
        self,
        model_id: str,
        dimension: int,
        supports_text: bool,
        trust_remote_code: bool = False,
        pretrained_name: Optional[str] = None,
    ):
        self.model_id = model_id
        self.pretrained_name = pretrained_name or model_id
        self.dimension = int(dimension)
        self.supports_text = bool(supports_text)
        self.trust_remote_code = bool(trust_remote_code)
        self.model = None
        self.processor = None
        self.device = "cpu"

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def _load_components(self):
        raise NotImplementedError

    def load(self) -> None:
        if self.is_loaded:
            return
        start = time.perf_counter()
        try:
            processor, model = self._load_components()
            self.device = _select_and_move_device(model)
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            self.processor = processor
            self.model = model
            elapsed = time.perf_counter() - start
            set_gauge(
                "vision_transfer_model_readiness",
                1.0,
                labels={"model_version": self.model_id},
            )
            observe_histogram(
                "vision_transfer_model_load_duration_seconds",
                elapsed,
                labels={"model_version": self.model_id, "status": "success"},
            )
            emit_event(
                "model_loaded",
                count_as_request=False,
                model_version=self.model_id,
                device=self.device,
                duration_ms=elapsed * 1000,
            )
        except Exception as exc:
            self.processor = None
            self.model = None
            self.device = "cpu"
            elapsed = time.perf_counter() - start
            set_gauge(
                "vision_transfer_model_readiness",
                0.0,
                labels={"model_version": self.model_id},
            )
            observe_histogram(
                "vision_transfer_model_load_duration_seconds",
                elapsed,
                labels={"model_version": self.model_id, "status": "error"},
            )
            emit_event(
                "model_load_failed",
                count_as_request=False,
                model_version=self.model_id,
                error_type=type(exc).__name__,
                error=str(exc),
                duration_ms=elapsed * 1000,
            )
            raise

    def unload(self) -> None:
        self.processor = None
        self.model = None
        self.device = "cpu"
        set_gauge(
            "vision_transfer_model_readiness",
            0.0,
            labels={"model_version": self.model_id},
        )


class HuggingFaceDualEncoderProvider(_BaseHuggingFaceProvider):
    """Config-driven Hugging Face dual-encoder adapter (CLIP, SigLIP, HF OpenCLIP)."""

    def __init__(
        self,
        model_id: str,
        dimension: int,
        trust_remote_code: bool = False,
        pretrained_name: Optional[str] = None,
    ):
        super().__init__(
            model_id=model_id,
            dimension=dimension,
            supports_text=True,
            trust_remote_code=trust_remote_code,
            pretrained_name=pretrained_name,
        )

    def _load_components(self):
        kwargs = {"trust_remote_code": self.trust_remote_code}
        processor = AutoProcessor.from_pretrained(self.pretrained_name, **kwargs)
        model = AutoModel.from_pretrained(self.pretrained_name, **kwargs)
        return processor, model

    def embed_image(self, image: Any) -> np.ndarray:
        if not self.is_loaded:
            self.load()
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = _extract_feature_tensor(self.model.get_image_features(**inputs))
        return _to_normalized_vector(features)

    def embed_text(self, text: str) -> np.ndarray:
        if not self.is_loaded:
            self.load()
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = _extract_feature_tensor(self.model.get_text_features(**inputs))
        return _to_normalized_vector(features)


class HuggingFaceImageOnlyProvider(_BaseHuggingFaceProvider):
    """Config-driven Hugging Face image-only encoder adapter (e.g., DINOv2)."""

    def __init__(
        self,
        model_id: str,
        dimension: int,
        trust_remote_code: bool = False,
        pretrained_name: Optional[str] = None,
    ):
        super().__init__(
            model_id=model_id,
            dimension=dimension,
            supports_text=False,
            trust_remote_code=trust_remote_code,
            pretrained_name=pretrained_name,
        )

    def _load_components(self):
        kwargs = {"trust_remote_code": self.trust_remote_code}
        processor = AutoProcessor.from_pretrained(self.pretrained_name, **kwargs)
        model = AutoModel.from_pretrained(self.pretrained_name, **kwargs)
        return processor, model

    def embed_image(self, image: Any) -> np.ndarray:
        if not self.is_loaded:
            self.load()
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = _extract_feature_tensor(self.model(**inputs))
        return _to_normalized_vector(features)


_DUAL_ENCODER_FAMILIES = {"dual_encoder", "clip", "siglip", "openclip"}
_IMAGE_ONLY_FAMILIES = {"image_only", "dinov2", "vit"}

DEFAULT_HF_PROVIDER_SPECS: List[Dict[str, Any]] = [
    {
        "model_id": "google/siglip-base-patch16-224",
        "family": "siglip",
        "dimension": 768,
        "trust_remote_code": False,
    },
    {
        "model_id": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "family": "openclip",
        "dimension": 512,
        "trust_remote_code": False,
    },
    {
        "model_id": "facebook/dinov2-small",
        "family": "dinov2",
        "dimension": 384,
        "trust_remote_code": False,
    },
]


def build_hf_provider_from_spec(spec: Dict[str, Any]) -> EmbeddingProvider:
    """Instantiates a Hugging Face EmbeddingProvider from a config mapping."""
    if not isinstance(spec, dict):
        raise ValueError("Provider config entry must be a dict.")
    model_id = spec.get("model_id")
    if not model_id or not isinstance(model_id, str):
        raise ValueError("Provider config entry requires a non-empty string 'model_id'.")
    dimension = spec.get("dimension")
    if not isinstance(dimension, int) or dimension < 1:
        raise ValueError(f"Provider '{model_id}' requires a positive integer 'dimension'.")

    family = str(spec.get("family", "dual_encoder")).strip().lower()
    trust_remote_code = bool(spec.get("trust_remote_code", False))
    pretrained_name = spec.get("pretrained_name") or model_id

    if family in _DUAL_ENCODER_FAMILIES:
        return HuggingFaceDualEncoderProvider(
            model_id=model_id,
            dimension=dimension,
            trust_remote_code=trust_remote_code,
            pretrained_name=pretrained_name,
        )
    if family in _IMAGE_ONLY_FAMILIES:
        return HuggingFaceImageOnlyProvider(
            model_id=model_id,
            dimension=dimension,
            trust_remote_code=trust_remote_code,
            pretrained_name=pretrained_name,
        )
    raise ValueError(f"Unsupported Hugging Face provider family '{family}' for '{model_id}'.")


def _parse_provider_specs(config: Union[Sequence[Dict[str, Any]], str, Path]) -> List[Dict[str, Any]]:
    if isinstance(config, (str, Path)):
        raw = str(config).strip()
        if not raw:
            return []
        candidate_path = Path(raw)
        if candidate_path.is_file():
            loaded = json.loads(candidate_path.read_text(encoding="utf-8"))
        else:
            loaded = json.loads(raw)
        if not isinstance(loaded, list):
            raise ValueError("Provider config JSON must be a list of provider definitions.")
        return loaded
    return list(config)


def register_providers_from_config(
    config: Union[Sequence[Dict[str, Any]], str, Path],
    registry: Optional[ModelRegistry] = None,
) -> List[EmbeddingProvider]:
    """Registers config-driven Hugging Face EmbeddingProvider adapters on a ModelRegistry."""
    target_registry = registry if registry is not None else model_registry
    specs = _parse_provider_specs(config)
    registered: List[EmbeddingProvider] = []
    for spec in specs:
        provider = build_hf_provider_from_spec(spec)
        target_registry.register_embedding_provider(
            provider,
            model_id=provider.model_id,
            trust_remote_code=bool(spec.get("trust_remote_code", False)),
        )
        registered.append(provider)
    return registered


def register_builtin_hf_providers(registry: Optional[ModelRegistry] = None) -> List[EmbeddingProvider]:
    """Registers built-in HF dual-encoder/image-only defaults and optional env overrides."""
    target_registry = registry if registry is not None else model_registry
    registered = register_providers_from_config(DEFAULT_HF_PROVIDER_SPECS, registry=target_registry)
    env_config = os.getenv("VISION_TRANSFER_MODELS_CONFIG")
    if env_config:
        registered.extend(register_providers_from_config(env_config, registry=target_registry))
    return registered


register_builtin_hf_providers(model_registry)

from abc import ABC, abstractmethod
from collections import OrderedDict
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np


class UnknownModelError(ValueError):
    """Raised when resolving a model identifier that is not registered."""


class UnsupportedModalityError(NotImplementedError):
    """Raised when an embedding provider does not support the requested modality."""


class EmbeddingProvider(ABC):
    """Pluggable embedding backend mapping images (and optionally text) to L2-normalized vectors."""

    model_id: str
    dimension: int
    supports_text: bool = False
    trust_remote_code: bool = False

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model weights are currently resident in memory."""

    @abstractmethod
    def load(self) -> None:
        """Loads model weights into memory."""

    @abstractmethod
    def unload(self) -> None:
        """Releases model weights from memory."""

    @abstractmethod
    def embed_image(self, image: Any) -> np.ndarray:
        """Returns an L2-normalized float32 vector of shape (dimension,)."""

    def embed_text(self, text: str) -> np.ndarray:
        """Returns an L2-normalized float32 vector of shape (dimension,), if supported."""
        raise UnsupportedModalityError(
            f"Embedding provider '{self.model_id}' does not support text embeddings."
        )


class VisionEnricher(ABC):
    """Pluggable perception model extracting structured Item Metadata from images."""

    model_id: str
    trust_remote_code: bool = False

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model weights are currently resident in memory."""

    @abstractmethod
    def load(self) -> None:
        """Loads model weights into memory."""

    @abstractmethod
    def unload(self) -> None:
        """Releases model weights from memory."""

    @abstractmethod
    def enrich_image(self, image: Any) -> Dict[str, Any]:
        """Extracts structured Item Metadata fields (e.g. tags, caption, ocr_text) for an image."""


ProviderFactory = Callable[[], EmbeddingProvider]
EnricherFactory = Callable[[], VisionEnricher]


class ModelRegistry:
    """Central catalog for registering, lazy-loading, and bounding memory of pluggable models."""

    def __init__(
        self,
        max_loaded_models: Optional[int] = None,
        default_model_id: str = "openai/clip-vit-base-patch32",
    ):
        if max_loaded_models is None:
            raw_cap = os.getenv("VISION_TRANSFER_MAX_LOADED_MODELS", "2")
            max_loaded_models = int(raw_cap)
        if max_loaded_models < 1:
            raise ValueError("max_loaded_models must be at least 1.")
        self.max_loaded_models = max_loaded_models
        self.default_model_id = default_model_id
        self._providers: Dict[str, EmbeddingProvider] = {}
        self._enrichers: Dict[str, VisionEnricher] = {}
        self._loaded_lru: "OrderedDict[tuple[str, str], Union[EmbeddingProvider, VisionEnricher]]" = OrderedDict()
        self._lock = threading.RLock()

    def _register_plugin(
        self,
        kind: str,
        store: Dict[str, Any],
        base_cls: type,
        plugin_or_factory: Any,
        *,
        model_id: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> Any:
        plugin = (
            plugin_or_factory
            if isinstance(plugin_or_factory, base_cls)
            else plugin_or_factory()
        )
        resolved_id = model_id or plugin.model_id
        plugin.model_id = resolved_id
        plugin.trust_remote_code = bool(trust_remote_code)
        lru_key = (kind, resolved_id)
        with self._lock:
            store[resolved_id] = plugin
            if plugin.is_loaded:
                self._loaded_lru[lru_key] = plugin
                self._loaded_lru.move_to_end(lru_key)
        return plugin

    def register_embedding_provider(
        self,
        provider_or_factory: Union[EmbeddingProvider, ProviderFactory],
        *,
        model_id: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> EmbeddingProvider:
        """Registers an EmbeddingProvider instance or zero-arg factory."""
        return self._register_plugin(
            "embedding",
            self._providers,
            EmbeddingProvider,
            provider_or_factory,
            model_id=model_id,
            trust_remote_code=trust_remote_code,
        )

    def register_vision_enricher(
        self,
        enricher_or_factory: Union[VisionEnricher, EnricherFactory],
        *,
        model_id: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> VisionEnricher:
        """Registers a VisionEnricher instance or zero-arg factory."""
        return self._register_plugin(
            "vision_enricher",
            self._enrichers,
            VisionEnricher,
            enricher_or_factory,
            model_id=model_id,
            trust_remote_code=trust_remote_code,
        )

    def _all_plugins(self):
        for mid, prov in self._providers.items():
            yield ("embedding", mid), prov
        for mid, enricher in self._enrichers.items():
            yield ("vision_enricher", mid), enricher

    def _evict_if_needed(self, incoming_key: tuple[str, str]) -> None:
        # Prune any plugins unloaded externally and sync any loaded externally.
        stale_keys = [key for key, plugin in self._loaded_lru.items() if not plugin.is_loaded]
        for key in stale_keys:
            self._loaded_lru.pop(key, None)
        for key, plugin in self._all_plugins():
            if key != incoming_key and plugin.is_loaded and key not in self._loaded_lru:
                self._loaded_lru[key] = plugin
        while len(self._loaded_lru) >= self.max_loaded_models:
            evict_key, evict_plugin = self._loaded_lru.popitem(last=False)
            if evict_key == incoming_key:
                continue
            if evict_plugin.is_loaded:
                evict_plugin.unload()

    def _get_plugin(
        self,
        kind: str,
        store: Dict[str, Any],
        target_id: str,
        error_label: str,
    ) -> Any:
        lru_key = (kind, target_id)
        with self._lock:
            if target_id not in store:
                raise UnknownModelError(f"Unknown {error_label} '{target_id}'.")
            plugin = store[target_id]
            if plugin.is_loaded:
                self._loaded_lru[lru_key] = plugin
                self._loaded_lru.move_to_end(lru_key)
                return plugin

            self._evict_if_needed(lru_key)
            plugin.load()
            self._loaded_lru[lru_key] = plugin
            self._loaded_lru.move_to_end(lru_key)
            return plugin

    def resolve_embedding_provider(self, model_id: Optional[str] = None) -> EmbeddingProvider:
        """Returns a registered EmbeddingProvider without loading its weights into memory."""
        target_id = model_id or self.default_model_id
        with self._lock:
            if target_id not in self._providers:
                raise UnknownModelError(f"Unknown embedding model '{target_id}'.")
            return self._providers[target_id]

    def get_embedding_provider(self, model_id: Optional[str] = None) -> EmbeddingProvider:
        target_id = model_id or self.default_model_id
        return self._get_plugin("embedding", self._providers, target_id, "embedding model")

    def resolve_vision_enricher(self, model_id: str) -> VisionEnricher:
        """Returns a registered VisionEnricher without loading its weights into memory."""
        with self._lock:
            if model_id not in self._enrichers:
                raise UnknownModelError(f"Unknown vision enricher '{model_id}'.")
            return self._enrichers[model_id]

    def get_vision_enricher(self, model_id: str) -> VisionEnricher:
        """Returns a registered VisionEnricher, lazy-loading its weights if needed."""
        return self._get_plugin("vision_enricher", self._enrichers, model_id, "vision enricher")

    def list_models(self) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        for model_id, provider in self._providers.items():
            entries.append(
                {
                    "model_id": model_id,
                    "kind": "embedding",
                    "dimension": int(provider.dimension),
                    "supports_text": bool(provider.supports_text),
                    "loaded": bool(provider.is_loaded),
                    "is_default": model_id == self.default_model_id,
                    "trust_remote_code": bool(provider.trust_remote_code),
                }
            )
        for model_id, enricher in self._enrichers.items():
            entry: Dict[str, Any] = {
                "model_id": model_id,
                "kind": "vision_enricher",
                "loaded": bool(enricher.is_loaded),
                "is_default": False,
                "trust_remote_code": bool(enricher.trust_remote_code),
            }
            if hasattr(enricher, "check_availability"):
                available, reason = enricher.check_availability()
                entry["available"] = bool(available)
                entry["unavailable_reason"] = reason
            entries.append(entry)
        return entries


model_registry = ModelRegistry()


def register_embedding_provider(
    provider_or_factory: Union[EmbeddingProvider, ProviderFactory],
    *,
    model_id: Optional[str] = None,
    trust_remote_code: bool = False,
) -> EmbeddingProvider:
    """Explicit Python plugin hook to register an EmbeddingProvider on the global registry."""
    return model_registry.register_embedding_provider(
        provider_or_factory,
        model_id=model_id,
        trust_remote_code=trust_remote_code,
    )


def register_vision_enricher(
    enricher_or_factory: Union[VisionEnricher, EnricherFactory],
    *,
    model_id: Optional[str] = None,
    trust_remote_code: bool = False,
) -> VisionEnricher:
    """Explicit Python plugin hook to register a VisionEnricher on the global registry."""
    return model_registry.register_vision_enricher(
        enricher_or_factory,
        model_id=model_id,
        trust_remote_code=trust_remote_code,
    )


# Ensure default built-in providers (CLIP, SigLIP, OpenCLIP, DINOv2) and enrichers are registered on import.
import core.engine  # noqa: E402,F401
import core.hf_providers  # noqa: E402,F401
import core.mirage_enricher  # noqa: E402,F401

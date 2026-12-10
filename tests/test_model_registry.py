import numpy as np
import pytest
import torch
from PIL import Image

from core.engine import InferenceEngine, ModelNotReadyError, engine
from core.model_registry import (
    EmbeddingProvider,
    ModelRegistry,
    UnknownModelError,
    UnsupportedModalityError,
    model_registry,
)


class FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        model_id: str,
        dimension: int = 384,
        supports_text: bool = False,
        trust_remote_code: bool = False,
    ):
        self.model_id = model_id
        self.dimension = dimension
        self.supports_text = supports_text
        self.trust_remote_code = trust_remote_code
        self.load_calls = 0
        self.unload_calls = 0
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        self._loaded = False

    def embed_image(self, image) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = 1.0
        return vec

    def embed_text(self, text: str) -> np.ndarray:
        if not self.supports_text:
            raise NotImplementedError("Text embedding unsupported")
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = 1.0
        return vec


def test_register_embedding_provider_lists_capabilities_and_enforces_trust_remote_code_false():
    registry = ModelRegistry()
    provider = FakeEmbeddingProvider(
        model_id="vendor/dinov2-small",
        dimension=384,
        supports_text=False,
        trust_remote_code=True,
    )

    registry.register_embedding_provider(provider)

    models = registry.list_models()
    assert models == [
        {
            "model_id": "vendor/dinov2-small",
            "kind": "embedding",
            "dimension": 384,
            "supports_text": False,
            "loaded": False,
            "is_default": False,
            "trust_remote_code": False,
        }
    ]
    assert provider.trust_remote_code is False

    with pytest.raises(UnknownModelError):
        registry.get_embedding_provider("vendor/nonexistent")


def test_registry_lazy_loads_provider_on_first_use():
    registry = ModelRegistry()
    provider = FakeEmbeddingProvider(model_id="vendor/lazy-clip", dimension=512, supports_text=True)

    registry.register_embedding_provider(provider)
    assert provider.is_loaded is False
    assert provider.load_calls == 0

    resolved_first = registry.get_embedding_provider("vendor/lazy-clip")
    assert resolved_first is provider
    assert provider.is_loaded is True
    assert provider.load_calls == 1

    resolved_second = registry.get_embedding_provider("vendor/lazy-clip")
    assert resolved_second is provider
    assert provider.load_calls == 1
    assert registry.list_models()[0]["loaded"] is True


def test_registry_evicts_least_recently_used_model_at_cap_and_reloads_on_demand():
    registry = ModelRegistry(max_loaded_models=2)
    p1 = FakeEmbeddingProvider("model/a", dimension=256)
    p2 = FakeEmbeddingProvider("model/b", dimension=384)
    p3 = FakeEmbeddingProvider("model/c", dimension=512)
    registry.register_embedding_provider(p1)
    registry.register_embedding_provider(p2)
    registry.register_embedding_provider(p3)

    # Load model/a, then model/b, then touch model/a so model/b becomes LRU
    registry.get_embedding_provider("model/a")
    registry.get_embedding_provider("model/b")
    registry.get_embedding_provider("model/a")
    assert p1.is_loaded is True
    assert p2.is_loaded is True

    # Loading model/c must evict model/b (LRU), keeping model/a and model/c loaded
    registry.get_embedding_provider("model/c")
    assert p1.is_loaded is True
    assert p2.is_loaded is False
    assert p2.unload_calls == 1
    assert p3.is_loaded is True

    # Accessing evicted model/b again lazy-reloads it and evicts model/a (now LRU)
    registry.get_embedding_provider("model/b")
    assert p2.is_loaded is True
    assert p2.load_calls == 2
    assert p1.is_loaded is False
    assert p1.unload_calls == 1
    assert p3.is_loaded is True


def test_default_clip_provider_registered_lazy_loads_with_trust_remote_code_false(
    monkeypatch: pytest.MonkeyPatch,
):
    import core.engine as engine_module

    # Ensure clean uninitialized state for engine during test
    monkeypatch.setattr(engine, "model", None)
    monkeypatch.setattr(engine, "processor", None)
    monkeypatch.setattr(engine, "ready", False)
    monkeypatch.setattr(engine, "device", "cpu")

    seen_kwargs = []

    class DummyParam:
        requires_grad = True

    class DummyProcessor:
        def __call__(self, images=None, text=None, return_tensors="pt", padding=True):
            return {"pixel_values": torch.ones((1, 3, 4, 4), dtype=torch.float32)}

    class DummyModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return [DummyParam()]

        def get_image_features(self, **kwargs):
            return torch.ones((1, 512), dtype=torch.float32) * 2.0

        def get_text_features(self, **kwargs):
            return torch.ones((1, 512), dtype=torch.float32) * 4.0

    @classmethod
    def fake_processor_from_pretrained(cls, name, **kwargs):
        seen_kwargs.append(("processor", name, kwargs))
        return DummyProcessor()

    @classmethod
    def fake_model_from_pretrained(cls, name, **kwargs):
        seen_kwargs.append(("model", name, kwargs))
        return DummyModel()

    monkeypatch.setattr(engine_module.CLIPProcessor, "from_pretrained", fake_processor_from_pretrained)
    monkeypatch.setattr(engine_module.CLIPModel, "from_pretrained", fake_model_from_pretrained)

    catalog = {m["model_id"]: m for m in model_registry.list_models()}
    assert "openai/clip-vit-base-patch32" in catalog
    clip_entry = catalog["openai/clip-vit-base-patch32"]
    assert clip_entry["dimension"] == 512
    assert clip_entry["supports_text"] is True
    assert clip_entry["is_default"] is True
    assert clip_entry["trust_remote_code"] is False
    assert clip_entry["loaded"] is False

    provider = model_registry.get_embedding_provider()
    assert provider.model_id == "openai/clip-vit-base-patch32"
    assert provider.is_loaded is True
    assert ("processor", "openai/clip-vit-base-patch32", {"trust_remote_code": False}) in seen_kwargs
    assert ("model", "openai/clip-vit-base-patch32", {"trust_remote_code": False}) in seen_kwargs

    img_vec = provider.embed_image(Image.new("RGB", (8, 8), color="red"))
    txt_vec = provider.embed_text("red shirt")
    assert img_vec.shape == (512,)
    assert txt_vec.shape == (512,)
    assert pytest.approx(np.linalg.norm(img_vec), rel=1e-5) == 1.0
    assert pytest.approx(np.linalg.norm(txt_vec), rel=1e-5) == 1.0

    provider.unload()
    assert provider.is_loaded is False
    with pytest.raises(ModelNotReadyError):
        engine.get_text_embedding("after unload")


def test_env_eviction_cap_explicit_trust_opt_in_and_image_only_text_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    class ImageOnlyProvider(EmbeddingProvider):
        def __init__(self, model_id: str, dimension: int = 384):
            self.model_id = model_id
            self.dimension = dimension
            self.supports_text = False
            self.trust_remote_code = False
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def load(self) -> None:
            self._loaded = True

        def unload(self) -> None:
            self._loaded = False

        def embed_image(self, image) -> np.ndarray:
            vec = np.zeros(self.dimension, dtype=np.float32)
            vec[0] = 1.0
            return vec

    monkeypatch.setenv("VISION_TRANSFER_MAX_LOADED_MODELS", "1")
    registry = ModelRegistry()
    assert registry.max_loaded_models == 1

    p1 = ImageOnlyProvider("vendor/img-only-1")
    p2 = ImageOnlyProvider("vendor/img-only-2")
    registry.register_embedding_provider(p1, trust_remote_code=True)
    registry.register_embedding_provider(p2)

    assert p1.trust_remote_code is True
    assert p2.trust_remote_code is False

    resolved_1 = registry.get_embedding_provider("vendor/img-only-1")
    with pytest.raises(UnsupportedModalityError):
        resolved_1.embed_text("cannot embed text")

    registry.get_embedding_provider("vendor/img-only-2")
    assert p1.is_loaded is False
    assert p2.is_loaded is True

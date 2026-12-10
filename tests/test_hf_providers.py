import numpy as np
import pytest
import torch
from PIL import Image

from core.hf_providers import (
    HuggingFaceDualEncoderProvider,
    HuggingFaceImageOnlyProvider,
    register_providers_from_config,
)
from core.model_registry import ModelRegistry, UnsupportedModalityError


def test_hf_dual_encoder_provider_lazy_loads_with_trust_remote_code_false_and_normalizes_vectors(
    monkeypatch: pytest.MonkeyPatch,
):
    import core.hf_providers as hf_providers

    seen_calls = []

    class DummyParam:
        requires_grad = True

    class DummyProcessor:
        def __call__(self, images=None, text=None, return_tensors="pt", padding=True):
            if images is not None:
                return {"pixel_values": torch.ones((1, 3, 4, 4), dtype=torch.float32)}
            return {"input_ids": torch.ones((1, 4), dtype=torch.long)}

    class DummyModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return [DummyParam()]

        def get_image_features(self, **kwargs):
            vec = torch.zeros((1, 768), dtype=torch.float32)
            vec[0, 0] = 3.0
            vec[0, 1] = 4.0
            return vec

        def get_text_features(self, **kwargs):
            vec = torch.zeros((1, 768), dtype=torch.float32)
            vec[0, 2] = 6.0
            vec[0, 3] = 8.0
            return vec

    def fake_processor_from_pretrained(model_id, **kwargs):
        seen_calls.append(("processor", model_id, kwargs))
        return DummyProcessor()

    def fake_model_from_pretrained(model_id, **kwargs):
        seen_calls.append(("model", model_id, kwargs))
        return DummyModel()

    monkeypatch.setattr(hf_providers.AutoProcessor, "from_pretrained", fake_processor_from_pretrained)
    monkeypatch.setattr(hf_providers.AutoModel, "from_pretrained", fake_model_from_pretrained)

    registry = ModelRegistry()
    provider = HuggingFaceDualEncoderProvider(
        model_id="google/siglip-base-patch16-224",
        dimension=768,
    )
    registry.register_embedding_provider(provider)

    assert provider.is_loaded is False
    assert provider.supports_text is True
    assert provider.trust_remote_code is False

    loaded = registry.get_embedding_provider("google/siglip-base-patch16-224")
    assert loaded.is_loaded is True
    assert ("processor", "google/siglip-base-patch16-224", {"trust_remote_code": False}) in seen_calls
    assert ("model", "google/siglip-base-patch16-224", {"trust_remote_code": False}) in seen_calls

    img_vec = loaded.embed_image(Image.new("RGB", (16, 16), color="red"))
    txt_vec = loaded.embed_text("red running shoe")

    assert img_vec.dtype == np.float32
    assert txt_vec.dtype == np.float32
    assert img_vec.shape == (768,)
    assert txt_vec.shape == (768,)
    assert pytest.approx(np.linalg.norm(img_vec), rel=1e-5) == 1.0
    assert pytest.approx(np.linalg.norm(txt_vec), rel=1e-5) == 1.0
    assert pytest.approx(float(img_vec[0]), rel=1e-5) == 0.6
    assert pytest.approx(float(img_vec[1]), rel=1e-5) == 0.8
    assert pytest.approx(float(txt_vec[2]), rel=1e-5) == 0.6
    assert pytest.approx(float(txt_vec[3]), rel=1e-5) == 0.8

    loaded.unload()
    assert loaded.is_loaded is False


def test_hf_image_only_provider_normalizes_image_vectors_rejects_text_and_respects_trust_opt_in(
    monkeypatch: pytest.MonkeyPatch,
):
    import core.hf_providers as hf_providers

    seen_calls = []

    class DummyParam:
        requires_grad = True

    class DummyImageProcessor:
        def __call__(self, images=None, return_tensors="pt"):
            return {"pixel_values": torch.ones((1, 3, 4, 4), dtype=torch.float32)}

    class DummyVisionOutput:
        def __init__(self):
            self.pooler_output = None
            hidden = torch.zeros((1, 5, 384), dtype=torch.float32)
            # CLS token at index 0
            hidden[0, 0, 0] = 3.0
            hidden[0, 0, 1] = 4.0
            self.last_hidden_state = hidden

    class DummyVisionModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return [DummyParam()]

        def __call__(self, **kwargs):
            return DummyVisionOutput()

    def fake_img_proc_from_pretrained(model_id, **kwargs):
        seen_calls.append(("processor", model_id, kwargs))
        return DummyImageProcessor()

    def fake_model_from_pretrained(model_id, **kwargs):
        seen_calls.append(("model", model_id, kwargs))
        return DummyVisionModel()

    monkeypatch.setattr(hf_providers.AutoProcessor, "from_pretrained", fake_img_proc_from_pretrained)
    monkeypatch.setattr(hf_providers.AutoModel, "from_pretrained", fake_model_from_pretrained)

    registry = ModelRegistry()
    default_trust = HuggingFaceImageOnlyProvider(
        model_id="facebook/dinov2-small",
        dimension=384,
        trust_remote_code=True,  # Registry registration overrides to False unless explicitly opted in
    )
    registry.register_embedding_provider(default_trust)
    assert default_trust.supports_text is False
    assert default_trust.trust_remote_code is False

    opted_in = HuggingFaceImageOnlyProvider(
        model_id="custom/dinov2-remote",
        dimension=384,
    )
    registry.register_embedding_provider(opted_in, trust_remote_code=True)
    assert opted_in.trust_remote_code is True

    loaded_default = registry.get_embedding_provider("facebook/dinov2-small")
    assert ("processor", "facebook/dinov2-small", {"trust_remote_code": False}) in seen_calls
    assert ("model", "facebook/dinov2-small", {"trust_remote_code": False}) in seen_calls

    vec = loaded_default.embed_image(Image.new("RGB", (16, 16), color="green"))
    assert vec.dtype == np.float32
    assert vec.shape == (384,)
    assert pytest.approx(np.linalg.norm(vec), rel=1e-5) == 1.0
    assert pytest.approx(float(vec[0]), rel=1e-5) == 0.6
    assert pytest.approx(float(vec[1]), rel=1e-5) == 0.8

    with pytest.raises(UnsupportedModalityError):
        loaded_default.embed_text("green jacket")

    loaded_opted_in = registry.get_embedding_provider("custom/dinov2-remote")
    assert ("processor", "custom/dinov2-remote", {"trust_remote_code": True}) in seen_calls
    assert ("model", "custom/dinov2-remote", {"trust_remote_code": True}) in seen_calls
    assert loaded_opted_in.is_loaded is True


def test_config_driven_registration_and_builtin_catalog_via_get_models(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    from collections import OrderedDict
    from starlette.testclient import TestClient

    from core.collection_manager import collection_manager
    from core.engine import engine
    from core.model_registry import model_registry
    from main import app

    custom_registry = ModelRegistry()
    registered = register_providers_from_config(
        [
            {"model_id": "google/siglip-so400m-patch14-384", "family": "siglip", "dimension": 1152},
            {"model_id": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "family": "openclip", "dimension": 1024},
            {"model_id": "facebook/dinov2-base", "family": "dinov2", "dimension": 768, "trust_remote_code": True},
        ],
        registry=custom_registry,
    )
    assert len(registered) == 3
    by_id = {m["model_id"]: m for m in custom_registry.list_models()}
    assert by_id["google/siglip-so400m-patch14-384"]["supports_text"] is True
    assert by_id["google/siglip-so400m-patch14-384"]["dimension"] == 1152
    assert by_id["google/siglip-so400m-patch14-384"]["trust_remote_code"] is False
    assert by_id["laion/CLIP-ViT-H-14-laion2B-s32B-b79K"]["supports_text"] is True
    assert by_id["laion/CLIP-ViT-H-14-laion2B-s32B-b79K"]["dimension"] == 1024
    assert by_id["facebook/dinov2-base"]["supports_text"] is False
    assert by_id["facebook/dinov2-base"]["dimension"] == 768
    assert by_id["facebook/dinov2-base"]["trust_remote_code"] is True

    # Global /models catalog includes built-in dual-encoder & image-only providers lazily
    monkeypatch.setattr(engine, "initialize", lambda *args, **kwargs: None)
    monkeypatch.setattr(collection_manager, "storage_dir", tmp_path)
    monkeypatch.setattr(collection_manager, "collections_dir", tmp_path / "collections")
    monkeypatch.setattr(collection_manager, "_collections", {})
    (tmp_path / "collections").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(model_registry, "_providers", dict(model_registry._providers))
    monkeypatch.setattr(model_registry, "_loaded_lru", OrderedDict(model_registry._loaded_lru))

    with TestClient(app) as client:
        res = client.get("/models")
        assert res.status_code == 200
        catalog = {m["model_id"]: m for m in res.json()["models"]}
        assert catalog["google/siglip-base-patch16-224"]["supports_text"] is True
        assert catalog["google/siglip-base-patch16-224"]["dimension"] == 768
        assert catalog["google/siglip-base-patch16-224"]["loaded"] is False
        assert catalog["google/siglip-base-patch16-224"]["trust_remote_code"] is False
        assert catalog["facebook/dinov2-small"]["supports_text"] is False
        assert catalog["facebook/dinov2-small"]["dimension"] == 384
        assert catalog["facebook/dinov2-small"]["loaded"] is False
        assert catalog["facebook/dinov2-small"]["trust_remote_code"] is False

import numpy as np
import pytest
import torch
from unittest.mock import MagicMock

from core.engine import InferenceEngine


def test_get_text_embedding_computes_l2_normalized_vector():
    engine = InferenceEngine()
    engine.device = "cpu"

    # Mock processor and model
    mock_processor = MagicMock()
    mock_processor.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    
    mock_model = MagicMock()
    # Unnormalized 512-dim feature tensor
    unnormalized_features = torch.ones((1, 512), dtype=torch.float32) * 3.0
    mock_model.get_text_features.return_value = unnormalized_features

    engine.processor = mock_processor
    engine.model = mock_model

    embedding = engine.get_text_embedding("running shoes")

    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (512,)
    assert embedding.dtype == np.float32
    # Verify L2 norm equals 1.0
    l2_norm = np.linalg.norm(embedding)
    assert pytest.approx(l2_norm, rel=1e-5) == 1.0

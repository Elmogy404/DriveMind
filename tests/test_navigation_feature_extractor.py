"""Tests for the navigation-aware PPO feature extractor."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from gymnasium import spaces

from vision.feature_extractor_v2 import DriveMindNavigationFeatureExtractor


def make_space():
    return spaces.Dict(
        {
            "image": spaces.Box(
                low=0,
                high=255,
                shape=(84, 84, 3, 3),
                dtype=np.uint8,
            ),
            "telemetry": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(4,),
                dtype=np.float32,
            ),
            "navigation": spaces.Box(
                low=np.array([[-1.0, -1.0, 0.0]] * 3, dtype=np.float32),
                high=np.array([[1.0, 1.0, 1.0]] * 3, dtype=np.float32),
                dtype=np.float32,
            ),
        }
    )


def test_navigation_feature_extractor_forward_and_backward():
    model = DriveMindNavigationFeatureExtractor(
        observation_space=make_space(),
        features_dim=256,
    )
    observations = {
        "image": torch.randint(0, 256, (4, 84, 84, 3, 3), dtype=torch.uint8),
        "telemetry": torch.rand(4, 4, dtype=torch.float32),
        "navigation": torch.rand(4, 3, 3, dtype=torch.float32),
    }

    features = model(observations)
    assert features.shape == (4, 256)
    assert torch.isfinite(features).all()

    features.mean().backward()
    assert model.cnn_encoder.cnn[0].weight.grad is not None
    assert model.telemetry_encoder.network[0].weight.grad is not None
    assert model.navigation_encoder.network[0].weight.grad is not None
    assert model.fusion.fusion_network[0].weight.grad is not None


def test_navigation_feature_extractor_rejects_wrong_navigation_shape():
    space = make_space()
    space.spaces["navigation"] = spaces.Box(
        low=-1.0,
        high=1.0,
        shape=(2, 3),
        dtype=np.float32,
    )
    with pytest.raises(ValueError, match="navigation shape"):
        DriveMindNavigationFeatureExtractor(observation_space=space)

"""Tests for the v6 VAE + navigation planner feature extractor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from gymnasium import spaces

from environments.navigation_planner import NAV_PLANNER_DIM
from vision.feature_extractor_v5 import DriveMindCameraVAEFeatureExtractor
from vision.vae import VAE, save_vae


def _make_space(*, include_planner: bool) -> spaces.Dict:
    values = {
        "image": spaces.Box(0, 255, (84, 84, 3, 1), dtype=np.uint8),
        "telemetry": spaces.Box(-10, 10, (4,), dtype=np.float32),
        "waypoints": spaces.Box(-1, 1, (15, 3), dtype=np.float32),
        "gps_imu": spaces.Box(-10, 10, (10,), dtype=np.float32),
        "traffic_light": spaces.Box(0, 1, (4,), dtype=np.float32),
    }
    if include_planner:
        values["navigation_planner"] = spaces.Box(
            -1, 1, (NAV_PLANNER_DIM,), dtype=np.float32
        )
    return spaces.Dict(values)


def _make_obs(batch: int, *, include_planner: bool) -> dict[str, torch.Tensor]:
    obs = {
        "image": torch.rand(batch, 84, 84, 3, 1) * 255.0,
        "telemetry": torch.randn(batch, 4),
        "waypoints": torch.randn(batch, 15, 3),
        "gps_imu": torch.randn(batch, 10),
        "traffic_light": torch.rand(batch, 4),
    }
    if include_planner:
        obs["navigation_planner"] = torch.randn(batch, NAV_PLANNER_DIM)
    return obs


def test_v6_extractor_uses_planner_and_keeps_vae_frozen(tmp_path: Path):
    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    extractor = DriveMindCameraVAEFeatureExtractor(
        _make_space(include_planner=True),
        features_dim=64,
        vae_checkpoint=str(path),
        planner_dim=NAV_PLANNER_DIM,
    )
    obs = _make_obs(3, include_planner=True)

    features = extractor(obs)
    assert features.shape == (3, 64)
    assert torch.isfinite(features).all()

    features.sum().backward()
    assert extractor.state_encoder[0].weight.grad is not None
    assert extractor.fusion[0].weight.grad is not None
    assert all(p.grad is None for p in extractor.vae.parameters())


def test_v6_extractor_rejects_missing_or_wrong_planner(tmp_path: Path):
    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    with pytest.raises(ValueError, match="navigation_planner"):
        DriveMindCameraVAEFeatureExtractor(
            _make_space(include_planner=False),
            features_dim=64,
            vae_checkpoint=str(path),
            planner_dim=NAV_PLANNER_DIM,
        )

    bad_space = _make_space(include_planner=True)
    bad_space.spaces["navigation_planner"] = spaces.Box(
        -1, 1, (NAV_PLANNER_DIM - 1,), dtype=np.float32
    )
    with pytest.raises(ValueError, match="navigation_planner"):
        DriveMindCameraVAEFeatureExtractor(
            bad_space,
            features_dim=64,
            vae_checkpoint=str(path),
            planner_dim=NAV_PLANNER_DIM,
        )


def test_v5_extractor_contract_is_unchanged(tmp_path: Path):
    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    extractor = DriveMindCameraVAEFeatureExtractor(
        _make_space(include_planner=False),
        features_dim=64,
        vae_checkpoint=str(path),
    )
    obs = _make_obs(2, include_planner=False)

    features = extractor(obs)
    assert features.shape == (2, 64)
    assert torch.isfinite(features).all()
    assert extractor.planner_dim == 0


def test_vae_encode_is_deterministic_and_finite():
    torch.manual_seed(0)
    vae = VAE(latent_dim=8).eval()
    images = torch.rand(4, 3, 84, 84)
    with torch.no_grad():
        first = vae.encode(images)
        second = vae.encode(images)
    assert first.shape == (4, 8)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second)

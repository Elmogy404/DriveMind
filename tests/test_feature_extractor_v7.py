"""Tests for v7 VAE + planner + lidar/obstacle feature extractor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from gymnasium import spaces

from environments.navigation_planner import NAV_PLANNER_DIM
from environments.obstacle_observation import OBSTACLE_FEATURE_DIM
from vision.feature_extractor_v5 import DriveMindCameraVAEFeatureExtractor
from vision.vae import VAE, save_vae


def _space(*, with_lidar: bool = True) -> spaces.Dict:
    values = {
        "image": spaces.Box(0, 255, (84, 84, 3, 1), dtype=np.uint8),
        "telemetry": spaces.Box(-10, 10, (4,), dtype=np.float32),
        "waypoints": spaces.Box(-1, 1, (15, 3), dtype=np.float32),
        "gps_imu": spaces.Box(-10, 10, (10,), dtype=np.float32),
        "traffic_light": spaces.Box(0, 1, (4,), dtype=np.float32),
        "navigation_planner": spaces.Box(
            -1, 1, (NAV_PLANNER_DIM,), dtype=np.float32
        ),
    }
    if with_lidar:
        values["lidar"] = spaces.Box(0, 1, (60,), dtype=np.float32)
        values["obstacle_features"] = spaces.Box(
            -1, 1, (OBSTACLE_FEATURE_DIM,), dtype=np.float32
        )
    return spaces.Dict(values)


def _obs(batch: int, *, with_lidar: bool = True) -> dict[str, torch.Tensor]:
    obs = {
        "image": torch.rand(batch, 84, 84, 3, 1) * 255.0,
        "telemetry": torch.randn(batch, 4),
        "waypoints": torch.randn(batch, 15, 3),
        "gps_imu": torch.randn(batch, 10),
        "traffic_light": torch.rand(batch, 4),
        "navigation_planner": torch.randn(batch, NAV_PLANNER_DIM),
    }
    if with_lidar:
        obs["lidar"] = torch.rand(batch, 60)
        obs["obstacle_features"] = torch.randn(batch, OBSTACLE_FEATURE_DIM)
    return obs


def test_v7_extractor_fuses_lidar_and_obstacles(tmp_path: Path):
    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    extractor = DriveMindCameraVAEFeatureExtractor(
        _space(with_lidar=True),
        features_dim=64,
        vae_checkpoint=str(path),
        planner_dim=NAV_PLANNER_DIM,
        lidar_dim=60,
        obstacle_dim=OBSTACLE_FEATURE_DIM,
    )
    obs = _obs(3, with_lidar=True)
    features = extractor(obs)
    assert features.shape == (3, 64)
    assert torch.isfinite(features).all()
    features.sum().backward()
    assert extractor.lidar_encoder.network[0].weight.grad is not None
    assert extractor.state_encoder[0].weight.grad is not None
    assert all(p.grad is None for p in extractor.vae.parameters())


def test_v7_extractor_requires_lidar_and_obstacle_keys(tmp_path: Path):
    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    with pytest.raises(ValueError, match="lidar"):
        DriveMindCameraVAEFeatureExtractor(
            _space(with_lidar=False),
            features_dim=64,
            vae_checkpoint=str(path),
            planner_dim=NAV_PLANNER_DIM,
            lidar_dim=60,
            obstacle_dim=OBSTACLE_FEATURE_DIM,
        )


def test_v6_extractor_still_works_without_lidar(tmp_path: Path):
    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    space = _space(with_lidar=False)
    extractor = DriveMindCameraVAEFeatureExtractor(
        space,
        features_dim=64,
        vae_checkpoint=str(path),
        planner_dim=NAV_PLANNER_DIM,
    )
    obs = _obs(2, with_lidar=False)
    features = extractor(obs)
    assert features.shape == (2, 64)
    assert extractor.lidar_dim == 0
    assert extractor.obstacle_dim == 0


def test_v8_extractor_fuses_lead_vehicle_features(tmp_path: Path):
    from environments.lead_vehicle_observation import LEAD_VEHICLE_DIM

    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    space = _space(with_lidar=True)
    space.spaces["lead_vehicle"] = spaces.Box(
        -1, 1, (LEAD_VEHICLE_DIM,), dtype=np.float32
    )
    extractor = DriveMindCameraVAEFeatureExtractor(
        space,
        features_dim=64,
        vae_checkpoint=str(path),
        planner_dim=NAV_PLANNER_DIM,
        lidar_dim=60,
        obstacle_dim=OBSTACLE_FEATURE_DIM,
        lead_dim=LEAD_VEHICLE_DIM,
    )
    obs = _obs(3, with_lidar=True)
    obs["lead_vehicle"] = torch.randn(3, LEAD_VEHICLE_DIM)
    features = extractor(obs)
    assert features.shape == (3, 64)
    assert torch.isfinite(features).all()
    features.sum().backward()
    assert extractor.lead_dim == LEAD_VEHICLE_DIM
    assert extractor.lidar_encoder.network[0].weight.grad is not None

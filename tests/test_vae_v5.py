"""Tests for the v5 VAE and camera feature extractor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from environments.rl_v5_env import RLV5Env
from vision.feature_extractor_v5 import DriveMindCameraVAEFeatureExtractor
from vision.vae import VAE, load_vae, save_vae, vae_loss


def test_vae_reconstructs_84x84_and_saves(tmp_path: Path):
    model = VAE(latent_dim=16)
    images = torch.rand(4, 3, 84, 84)
    recon, mu, logvar = model(images)
    assert recon.shape == images.shape
    assert mu.shape == (4, 16)
    assert logvar.shape == (4, 16)
    loss, recon_loss, kl = vae_loss(recon, images, mu, logvar)
    assert torch.isfinite(loss)
    assert loss >= 0.0

    path = save_vae(tmp_path / "vae.pt", model, metadata={"test": True})
    loaded, payload = load_vae(path)
    assert loaded.latent_dim == 16
    assert payload["metadata"]["test"] is True


def test_camera_vae_feature_extractor_shapes_and_gradients(tmp_path: Path):
    vae = VAE(latent_dim=8)
    path = save_vae(tmp_path / "vae.pt", vae)
    observation_space = spaces.Dict(
        {
            "image": spaces.Box(0, 255, (84, 84, 3, 1), dtype=np.uint8),
            "telemetry": spaces.Box(-10, 10, (4,), dtype=np.float32),
            "waypoints": spaces.Box(-1, 1, (15, 3), dtype=np.float32),
            "gps_imu": spaces.Box(-10, 10, (10,), dtype=np.float32),
            "traffic_light": spaces.Box(0, 1, (4,), dtype=np.float32),
        }
    )
    extractor = DriveMindCameraVAEFeatureExtractor(
        observation_space,
        features_dim=64,
        vae_checkpoint=str(path),
    )
    batch = 3
    obs = {
        "image": torch.rand(batch, 84, 84, 3, 1) * 255.0,
        "telemetry": torch.randn(batch, 4),
        "waypoints": torch.randn(batch, 15, 3),
        "gps_imu": torch.randn(batch, 10),
        "traffic_light": torch.rand(batch, 4),
    }
    features = extractor(obs)
    assert features.shape == (batch, 64)
    assert torch.isfinite(features).all()
    features.sum().backward()
    assert extractor.state_encoder[0].weight.grad is not None
    assert extractor.fusion[0].weight.grad is not None
    # Frozen VAE should have no parameter gradients.
    assert all(p.grad is None for p in extractor.vae.parameters())

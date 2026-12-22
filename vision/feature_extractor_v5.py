"""Feature extractor for observation v5: frozen VAE + sensor/waypoint fusion."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from environments.rl_observation import (
    V5_GPS_IMU_DIM,
    V5_TRAFFIC_LIGHT_DIM,
    V5_WAYPOINT_COUNT,
    V5_WAYPOINT_FEATURES,
)
from vision.vae import load_vae


class DriveMindCameraVAEFeatureExtractor(BaseFeaturesExtractor):
    """Fuse VAE camera latent with telemetry, 15 waypoints, GPS/IMU and light."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        *,
        features_dim: int = 256,
        vae_checkpoint: str = "",
        latent_dim: int = 32,
        freeze_vae: bool = True,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        required = {"image", "telemetry", "waypoints", "gps_imu", "traffic_light"}
        missing = required - set(observation_space.spaces)
        if missing:
            raise ValueError(f"Observation v5 is missing keys: {sorted(missing)}")
        image_space = observation_space.spaces["image"]
        if tuple(image_space.shape) != (84, 84, 3, 1):
            raise ValueError(
                f"Observation v5 expects image (84, 84, 3, 1), got {image_space.shape}"
            )
        if image_space.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got {image_space.dtype}")
        telemetry_space = observation_space.spaces["telemetry"]
        waypoint_space = observation_space.spaces["waypoints"]
        gps_space = observation_space.spaces["gps_imu"]
        light_space = observation_space.spaces["traffic_light"]
        if tuple(waypoint_space.shape) != (V5_WAYPOINT_COUNT, V5_WAYPOINT_FEATURES):
            raise ValueError(f"Expected waypoints (15, 3), got {waypoint_space.shape}")
        if tuple(gps_space.shape) != (V5_GPS_IMU_DIM,):
            raise ValueError(f"Expected gps_imu ({V5_GPS_IMU_DIM},), got {gps_space.shape}")
        if tuple(light_space.shape) != (V5_TRAFFIC_LIGHT_DIM,):
            raise ValueError(
                f"Expected traffic_light ({V5_TRAFFIC_LIGHT_DIM},), got {light_space.shape}"
            )
        self.telemetry_dim = int(telemetry_space.shape[0])
        self.waypoint_dim = V5_WAYPOINT_COUNT * V5_WAYPOINT_FEATURES
        self.gps_dim = V5_GPS_IMU_DIM
        self.light_dim = V5_TRAFFIC_LIGHT_DIM
        self.latent_dim = int(latent_dim)
        self.vae_checkpoint = str(vae_checkpoint)
        if not self.vae_checkpoint:
            raise ValueError("vae_checkpoint must be provided for observation v5")
        self.vae, payload = load_vae(self.vae_checkpoint, device="cpu")
        self.latent_dim = int(payload.get("latent_dim", self.latent_dim))
        if freeze_vae:
            for parameter in self.vae.parameters():
                parameter.requires_grad_(False)
            self.vae.eval()
        self.freeze_vae = bool(freeze_vae)

        state_dim = self.telemetry_dim + self.waypoint_dim + self.gps_dim + self.light_dim
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.latent_dim + 128, 256),
            nn.ReLU(),
            nn.Linear(256, int(features_dim)),
            nn.ReLU(),
        )

    def _encode_image(self, image: torch.Tensor) -> torch.Tensor:
        # Incoming SB3 image is (B, H, W, C, F) in raw uint8 range [0, 255].
        # SB3's is_image_space() does not treat a 4-D stacked image box as an
        # image space, so we perform the [0, 1] scaling explicitly here.
        if image.ndim != 5:
            raise ValueError(f"Expected 5-D image tensor, got {tuple(image.shape)}")
        batch = image.shape[0]
        image = image.permute(0, 4, 3, 1, 2).reshape(batch, -1, 84, 84)
        image = image.to(dtype=torch.float32).div_(255.0)
        if self.freeze_vae:
            with torch.no_grad():
                return self.vae.encode(image)
        return self.vae.encode(image)

    def forward(self, observations: dict) -> torch.Tensor:
        image = observations["image"]
        telemetry = observations["telemetry"].to(dtype=torch.float32)
        waypoints = observations["waypoints"].to(dtype=torch.float32).reshape(
            -1, self.waypoint_dim
        )
        gps_imu = observations["gps_imu"].to(dtype=torch.float32)
        light = observations["traffic_light"].to(dtype=torch.float32)
        latent = self._encode_image(image)
        state = torch.cat([telemetry, waypoints, gps_imu, light], dim=-1)
        state_features = self.state_encoder(state)
        return self.fusion(torch.cat([latent, state_features], dim=-1))

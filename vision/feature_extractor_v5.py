"""Feature extractor for observation v5/v6/v7: frozen VAE + sensor/planner fusion."""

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
from vision.lidar_encoder import LidarEncoder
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
        planner_dim: int = 0,
        lidar_dim: int = 0,
        obstacle_dim: int = 0,
        lead_dim: int = 0,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        for name, value in (
            ("planner_dim", planner_dim),
            ("lidar_dim", lidar_dim),
            ("obstacle_dim", obstacle_dim),
            ("lead_dim", lead_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{name} must be a non-negative integer, got {value!r}"
                )
        self.planner_dim = int(planner_dim)
        self.lidar_dim = int(lidar_dim)
        self.obstacle_dim = int(obstacle_dim)
        self.lead_dim = int(lead_dim)
        required = {"image", "telemetry", "waypoints", "gps_imu", "traffic_light"}
        if self.planner_dim > 0:
            required.add("navigation_planner")
        if self.lidar_dim > 0:
            required.add("lidar")
        if self.obstacle_dim > 0:
            required.add("obstacle_features")
        if self.lead_dim > 0:
            required.add("lead_vehicle")
        missing = required - set(observation_space.spaces)
        if missing:
            raise ValueError(f"Observation is missing keys: {sorted(missing)}")
        image_space = observation_space.spaces["image"]
        if tuple(image_space.shape) != (84, 84, 3, 1):
            raise ValueError(
                f"Observation expects image (84, 84, 3, 1), got {image_space.shape}"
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
        if self.planner_dim > 0:
            planner_space = observation_space.spaces["navigation_planner"]
            if tuple(planner_space.shape) != (self.planner_dim,):
                raise ValueError(
                    f"Expected navigation_planner ({self.planner_dim},), "
                    f"got {planner_space.shape}"
                )
        if self.lidar_dim > 0:
            lidar_space = observation_space.spaces["lidar"]
            if tuple(lidar_space.shape) != (self.lidar_dim,):
                raise ValueError(
                    f"Expected lidar ({self.lidar_dim},), got {lidar_space.shape}"
                )
        if self.obstacle_dim > 0:
            obstacle_space = observation_space.spaces["obstacle_features"]
            if tuple(obstacle_space.shape) != (self.obstacle_dim,):
                raise ValueError(
                    "Expected obstacle_features "
                    f"({self.obstacle_dim},), got {obstacle_space.shape}"
                )
        if self.lead_dim > 0:
            lead_space = observation_space.spaces["lead_vehicle"]
            if tuple(lead_space.shape) != (self.lead_dim,):
                raise ValueError(
                    f"Expected lead_vehicle ({self.lead_dim},), "
                    f"got {lead_space.shape}"
                )
        self.telemetry_dim = int(telemetry_space.shape[0])
        self.waypoint_dim = V5_WAYPOINT_COUNT * V5_WAYPOINT_FEATURES
        self.gps_dim = V5_GPS_IMU_DIM
        self.light_dim = V5_TRAFFIC_LIGHT_DIM
        self.latent_dim = int(latent_dim)
        self.vae_checkpoint = str(vae_checkpoint)
        if not self.vae_checkpoint:
            raise ValueError("vae_checkpoint must be provided for camera VAE observations")
        self.vae, payload = load_vae(self.vae_checkpoint, device="cpu")
        self.latent_dim = int(payload.get("latent_dim", self.latent_dim))
        if freeze_vae:
            for parameter in self.vae.parameters():
                parameter.requires_grad_(False)
            self.vae.eval()
        self.freeze_vae = bool(freeze_vae)

        state_dim = (
            self.telemetry_dim
            + self.waypoint_dim
            + self.gps_dim
            + self.light_dim
            + self.planner_dim
            + self.obstacle_dim
            + self.lead_dim
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        if self.lidar_dim > 0:
            self.lidar_encoder = LidarEncoder(
                input_dim=self.lidar_dim, output_dim=64
            )
            fusion_input_dim = self.latent_dim + 128 + 64
        else:
            self.lidar_encoder = None
            fusion_input_dim = self.latent_dim + 128
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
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
        state_parts = [telemetry, waypoints, gps_imu, light]
        if self.planner_dim > 0:
            planner = observations["navigation_planner"].to(dtype=torch.float32)
            if planner.shape[-1] != self.planner_dim:
                raise ValueError(
                    f"Expected navigation_planner ({self.planner_dim},), "
                    f"got {planner.shape}"
                )
            state_parts.append(planner.reshape(-1, self.planner_dim))
        if self.obstacle_dim > 0:
            obstacle = observations["obstacle_features"].to(dtype=torch.float32)
            if obstacle.shape[-1] != self.obstacle_dim:
                raise ValueError(
                    f"Expected obstacle_features ({self.obstacle_dim},), "
                    f"got {obstacle.shape}"
                )
            state_parts.append(obstacle.reshape(-1, self.obstacle_dim))
        if self.lead_dim > 0:
            lead = observations["lead_vehicle"].to(dtype=torch.float32)
            if lead.shape[-1] != self.lead_dim:
                raise ValueError(
                    f"Expected lead_vehicle ({self.lead_dim},), got {lead.shape}"
                )
            state_parts.append(lead.reshape(-1, self.lead_dim))
        state = torch.cat(state_parts, dim=-1)
        state_features = self.state_encoder(state)
        fusion_parts = [latent, state_features]
        if self.lidar_dim > 0:
            lidar = observations["lidar"].to(dtype=torch.float32).reshape(
                -1, self.lidar_dim
            )
            fusion_parts.append(self.lidar_encoder(lidar))
        return self.fusion(torch.cat(fusion_parts, dim=-1))

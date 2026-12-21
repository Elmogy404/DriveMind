import numpy as np
import torch

from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from vision.contract import (
    PPO_IMAGE_SHAPE,
    PPO_LIDAR_DIM,
    PPO_LIDAR_SHAPE,
    PPO_NAVIGATION_DIM,
    PPO_NAVIGATION_SHAPE,
    PPO_TELEMETRY_DIM_V2,
)
from vision.cnn_encoder import CNNEncoder
from vision.fusion_v3 import FeatureFusionV3
from vision.lidar_encoder import LidarEncoder
from vision.navigation_encoder import NavigationEncoder
from vision.telemetry_encoder import TelemetryEncoder


class DriveMindSensorFusionFeatureExtractor(BaseFeaturesExtractor):
    """Camera + telemetry + route waypoints + lidar fusion extractor (v3)."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        image_feature_dim: int = 512,
        telemetry_feature_dim: int = 64,
        navigation_feature_dim: int = 64,
        lidar_feature_dim: int = 64,
        features_dim: int = 256,
    ):
        super().__init__(observation_space, features_dim=features_dim)

        required = {"image", "telemetry", "navigation", "lidar"}
        missing = required - set(observation_space.spaces)
        if missing:
            raise ValueError(
                "Sensor-fusion observation space is missing keys: "
                f"{sorted(missing)}"
            )

        image_space = observation_space.spaces["image"]
        telemetry_space = observation_space.spaces["telemetry"]
        navigation_space = observation_space.spaces["navigation"]
        lidar_space = observation_space.spaces["lidar"]

        if tuple(image_space.shape) != PPO_IMAGE_SHAPE:
            raise ValueError(
                f"PPO pipeline is locked to image shape {PPO_IMAGE_SHAPE}, "
                f"got {tuple(image_space.shape)}."
            )
        if image_space.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got {image_space.dtype}")
        if image_space.low.min() != 0 or image_space.high.max() != 255:
            raise ValueError("Expected image range [0, 255].")

        if tuple(telemetry_space.shape) != (PPO_TELEMETRY_DIM_V2,):
            raise ValueError(
                f"Expected {PPO_TELEMETRY_DIM_V2} telemetry features, "
                f"got {tuple(telemetry_space.shape)}."
            )
        if tuple(navigation_space.shape) != PPO_NAVIGATION_SHAPE:
            raise ValueError(
                f"Expected navigation shape {PPO_NAVIGATION_SHAPE}, "
                f"got {tuple(navigation_space.shape)}."
            )
        if tuple(lidar_space.shape) != PPO_LIDAR_SHAPE:
            raise ValueError(
                f"Expected lidar shape {PPO_LIDAR_SHAPE}, "
                f"got {tuple(lidar_space.shape)}."
            )
        if lidar_space.dtype != np.float32:
            raise ValueError(f"Expected float32 lidar, got {lidar_space.dtype}")

        height, width, channels, frames = image_space.shape
        self.image_channels = channels * frames
        self.image_height = height
        self.image_width = width

        self.cnn_encoder = CNNEncoder(
            output_dim=image_feature_dim,
            in_channels=self.image_channels,
            input_height=self.image_height,
            input_width=self.image_width,
        )
        self.telemetry_encoder = TelemetryEncoder(
            input_dim=PPO_TELEMETRY_DIM_V2,
            output_dim=telemetry_feature_dim,
        )
        self.navigation_encoder = NavigationEncoder(
            input_dim=PPO_NAVIGATION_DIM,
            output_dim=navigation_feature_dim,
        )
        self.lidar_encoder = LidarEncoder(
            input_dim=PPO_LIDAR_DIM,
            output_dim=lidar_feature_dim,
        )
        self.fusion = FeatureFusionV3(
            image_feature_dim=image_feature_dim,
            telemetry_feature_dim=telemetry_feature_dim,
            navigation_feature_dim=navigation_feature_dim,
            lidar_feature_dim=lidar_feature_dim,
            output_dim=features_dim,
        )

    def forward(self, observations: dict) -> torch.Tensor:
        image = observations["image"]
        telemetry = observations["telemetry"]
        navigation = observations["navigation"]
        lidar = observations["lidar"]

        batch_size = image.shape[0]

        # (B, H, W, C, F) -> (B, F, C, H, W)
        image = image.permute(0, 4, 3, 1, 2)
        image = image.reshape(
            batch_size,
            self.image_channels,
            self.image_height,
            self.image_width,
        )
        # SB3's preprocess_obs() already scales uint8 images to [0, 1].
        # See vision/feature_extractor.py for the rationale.
        image = image.to(dtype=torch.float32)

        image_features = self.cnn_encoder(image)
        telemetry_features = self.telemetry_encoder(telemetry)
        navigation_features = self.navigation_encoder(navigation)
        lidar_features = self.lidar_encoder(lidar)

        return self.fusion(
            image_features,
            telemetry_features,
            navigation_features,
            lidar_features,
        )

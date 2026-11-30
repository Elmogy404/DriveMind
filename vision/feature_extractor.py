import torch
import torch.nn as nn

from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from vision.cnn_encoder import CNNEncoder
from vision.telemetry_encoder import TelemetryEncoder
from vision.fusion import FeatureFusion


class DriveMindFeatureExtractor(BaseFeaturesExtractor):

    def __init__(
        self,
        observation_space: spaces.Dict,
        image_feature_dim: int = 512,
        telemetry_feature_dim: int = 64,
        features_dim: int = 256,
    ):
        super().__init__(
            observation_space,
            features_dim=features_dim
        )

        # Get observation spaces
        image_space = observation_space.spaces["image"]
        telemetry_space = observation_space.spaces["telemetry"]

        # Validate image shape
        if len(image_space.shape) != 4:
            raise ValueError(
                f"Expected image shape (H, W, C, F), "
                f"got {image_space.shape}"
            )

        height, width, channels, frames = image_space.shape

        self.image_channels = channels * frames
        self.image_height = height
        self.image_width = width

        # Validate telemetry dimension
        telemetry_dim = telemetry_space.shape[0]

        if telemetry_dim != 6:
            raise ValueError(
                f"Expected 6 telemetry features, got {telemetry_dim}"
            )

        # Encoders
        self.cnn_encoder = CNNEncoder(
            output_dim=image_feature_dim
        )

        self.telemetry_encoder = TelemetryEncoder(
            input_dim=telemetry_dim,
            output_dim=telemetry_feature_dim
        )

        # Feature fusion
        self.fusion = FeatureFusion(
            image_feature_dim=image_feature_dim,
            telemetry_feature_dim=telemetry_feature_dim,
            output_dim=features_dim
        )

    def forward(self, observations: dict) -> torch.Tensor:

        image = observations["image"]
        telemetry = observations["telemetry"]

        # Input image:
        # (Batch, Height, Width, Channels, Frames)

        batch_size = image.shape[0]

        # Convert to:
        # (Batch, Frames, Channels, Height, Width)

        image = image.permute(0, 4, 3, 1, 2)

        # Merge frames and RGB channels:
        # (Batch, 9, Height, Width)

        image = image.reshape(
            batch_size,
            self.image_channels,
            self.image_height,
            self.image_width
        )

        # Extract visual features
        image_features = self.cnn_encoder(image)

        # Extract telemetry features
        telemetry_features = self.telemetry_encoder(telemetry)

        # Combine both representations
        fused_features = self.fusion(
            image_features,
            telemetry_features
        )

        return fused_features

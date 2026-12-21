import numpy as np
import torch

from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from vision.contract import PPO_IMAGE_SHAPE, PPO_TELEMETRY_DIM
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

        image_space = observation_space.spaces["image"]
        telemetry_space = observation_space.spaces["telemetry"]

        if tuple(image_space.shape) != PPO_IMAGE_SHAPE:
            raise ValueError(
                f"PPO pipeline is locked to image shape {PPO_IMAGE_SHAPE}, "
                f"got {tuple(image_space.shape)}. Unlock the CNN and retrain "
                "the model before changing the environment image shape."
            )

        if image_space.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 image, got {image_space.dtype}"
            )

        if image_space.low.min() != 0 or image_space.high.max() != 255:
            raise ValueError(
                "Expected image range [0, 255]."
            )

        height, width, channels, frames = image_space.shape

        self.image_channels = channels * frames
        self.image_height = height
        self.image_width = width

        telemetry_dim = telemetry_space.shape[0]

        if telemetry_dim != PPO_TELEMETRY_DIM:
            raise ValueError(
                f"Expected {PPO_TELEMETRY_DIM} telemetry features, "
                f"got {telemetry_dim}"
            )

        self.cnn_encoder = CNNEncoder(
            output_dim=image_feature_dim,
            in_channels=self.image_channels,
            input_height=self.image_height,
            input_width=self.image_width,
        )

        self.telemetry_encoder = TelemetryEncoder(
            input_dim=telemetry_dim,
            output_dim=telemetry_feature_dim
        )

        self.fusion = FeatureFusion(
            image_feature_dim=image_feature_dim,
            telemetry_feature_dim=telemetry_feature_dim,
            output_dim=features_dim
        )

    def forward(self, observations: dict) -> torch.Tensor:

        image = observations["image"]
        telemetry = observations["telemetry"]

        batch_size = image.shape[0]

        # (B, H, W, C, F) -> (B, F, C, H, W)
        image = image.permute(0, 4, 3, 1, 2)

        # (B, F, C, H, W) -> (B, F*C, H, W)
        image = image.reshape(
            batch_size,
            self.image_channels,
            self.image_height,
            self.image_width
        )

        # SB3's preprocess_obs() has already converted the uint8 image to
        # float32 in [0, 1].  Do not divide by 255 again: doing so feeds the
        # CNN values in [0, 1/255] and changes both initialisation and
        # gradient scale.  Behaviour-cloning code that calls this extractor
        # directly must perform the /255 conversion itself.
        image = image.to(dtype=torch.float32)

        image_features = self.cnn_encoder(image)

        telemetry_features = self.telemetry_encoder(
            telemetry
        )

        fused_features = self.fusion(
            image_features,
            telemetry_features
        )

        return fused_features
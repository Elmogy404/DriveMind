import torch
import torch.nn as nn


class FeatureFusionV2(nn.Module):
    """Fuse image, telemetry and navigation features before the PPO heads."""

    def __init__(
        self,
        image_feature_dim=512,
        telemetry_feature_dim=64,
        navigation_feature_dim=64,
        output_dim=256,
    ):
        super().__init__()

        self.image_feature_dim = image_feature_dim
        self.telemetry_feature_dim = telemetry_feature_dim
        self.navigation_feature_dim = navigation_feature_dim

        input_dim = (
            image_feature_dim
            + telemetry_feature_dim
            + navigation_feature_dim
        )

        self.fusion_network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(self, image_features, telemetry_features, navigation_features):
        if image_features.shape[-1] != self.image_feature_dim:
            raise ValueError(
                f"Expected image features dimension {self.image_feature_dim}, "
                f"got {image_features.shape[-1]}"
            )
        if telemetry_features.shape[-1] != self.telemetry_feature_dim:
            raise ValueError(
                f"Expected telemetry features dimension "
                f"{self.telemetry_feature_dim}, got {telemetry_features.shape[-1]}"
            )
        if navigation_features.shape[-1] != self.navigation_feature_dim:
            raise ValueError(
                f"Expected navigation features dimension "
                f"{self.navigation_feature_dim}, got {navigation_features.shape[-1]}"
            )
        if not (
            image_features.shape[:-1]
            == telemetry_features.shape[:-1]
            == navigation_features.shape[:-1]
        ):
            raise ValueError(
                "Image, telemetry and navigation batch dimensions must match."
            )

        combined = torch.cat(
            [image_features, telemetry_features, navigation_features],
            dim=-1,
        )
        return self.fusion_network(combined)

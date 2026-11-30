import torch
import torch.nn as nn


class FeatureFusion(nn.Module):

    def __init__(self, image_feature_dim=512, telemetry_feature_dim=64, output_dim=256):
        super().__init__()

        self.image_feature_dim = image_feature_dim
        self.telemetry_feature_dim = telemetry_feature_dim

        # Total input features: 512 + 64 = 576
        input_dim = image_feature_dim + telemetry_feature_dim

        self.fusion_network = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Linear(512, output_dim), nn.ReLU()
        )

        self.output_dim = output_dim

    def forward(self, image_features, telemetry_features):

        if image_features.shape[-1] != self.image_feature_dim:
            raise ValueError(
                f"Expected image features dimension "
                f"{self.image_feature_dim}, "
                f"got {image_features.shape[-1]}"
            )

        if telemetry_features.shape[-1] != self.telemetry_feature_dim:
            raise ValueError(
                f"Expected telemetry features dimension "
                f"{self.telemetry_feature_dim}, "
                f"got {telemetry_features.shape[-1]}"
            )

        if image_features.shape[:-1] != telemetry_features.shape[:-1]:
            raise ValueError("Image and telemetry batch dimensions must match.")

        # Concatenate both feature vectors
        combined_features = torch.cat([image_features, telemetry_features], dim=-1)

        # Pass through fusion network
        fused_features = self.fusion_network(combined_features)

        return fused_features

import torch
import torch.nn as nn


class FeatureFusionV3(nn.Module):
    """Fuse image, telemetry, navigation and lidar features.

    The concatenation order is deliberately image, telemetry, navigation,
    lidar.  Keeping lidar last lets a v3 policy warm-start its fusion layer
    from a v2 checkpoint: the first three blocks have identical dimensions and
    the new lidar columns can start at zero.
    """

    def __init__(
        self,
        image_feature_dim=512,
        telemetry_feature_dim=64,
        navigation_feature_dim=64,
        lidar_feature_dim=64,
        output_dim=256,
    ):
        super().__init__()

        self.image_feature_dim = image_feature_dim
        self.telemetry_feature_dim = telemetry_feature_dim
        self.navigation_feature_dim = navigation_feature_dim
        self.lidar_feature_dim = lidar_feature_dim

        input_dim = (
            image_feature_dim
            + telemetry_feature_dim
            + navigation_feature_dim
            + lidar_feature_dim
        )

        self.fusion_network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(
        self,
        image_features,
        telemetry_features,
        navigation_features,
        lidar_features,
    ):
        expected = {
            "image": (self.image_feature_dim, image_features),
            "telemetry": (self.telemetry_feature_dim, telemetry_features),
            "navigation": (
                self.navigation_feature_dim,
                navigation_features,
            ),
            "lidar": (self.lidar_feature_dim, lidar_features),
        }
        for name, (dim, tensor) in expected.items():
            if tensor.shape[-1] != dim:
                raise ValueError(
                    f"Expected {name} features dimension {dim}, "
                    f"got {tensor.shape[-1]}"
                )
        batch_shapes = {tensor.shape[:-1] for _, tensor in expected.values()}
        if len(batch_shapes) != 1:
            raise ValueError(
                "Image, telemetry, navigation and lidar batch dimensions "
                "must match."
            )

        combined = torch.cat(
            [
                image_features,
                telemetry_features,
                navigation_features,
                lidar_features,
            ],
            dim=-1,
        )
        return self.fusion_network(combined)

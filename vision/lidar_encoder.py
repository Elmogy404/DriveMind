import torch
import torch.nn as nn


class LidarEncoder(nn.Module):
    """MLP encoder for the normalized 360-degree lidar vector."""

    def __init__(self, input_dim=60, output_dim=64):
        super().__init__()

        if input_dim < 1 or output_dim < 1:
            raise ValueError(
                "input_dim and output_dim must be >= 1, "
                f"got {input_dim}, {output_dim}."
            )

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.ReLU(),
        )

    def forward(self, lidar):
        if lidar.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} lidar features, "
                f"got {lidar.shape[-1]}."
            )
        if not torch.isfinite(lidar).all():
            raise ValueError("Lidar observation contains NaN or Inf values.")
        return self.network(lidar)

import torch
import torch.nn as nn


class NavigationEncoder(nn.Module):
    """MLP encoder for local route waypoints.

    Input is ``(batch, 3, 3)``: three waypoints, each
    ``[forward_scaled, lateral_scaled, valid]``.  The encoder flattens the
    waypoint axis before applying the MLP.
    """

    def __init__(self, input_dim=9, output_dim=64):
        super().__init__()

        if input_dim < 1 or output_dim < 1:
            raise ValueError(
                "input_dim and output_dim must be >= 1, "
                f"got {input_dim}, {output_dim}."
            )

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
            nn.ReLU(),
        )

    def forward(self, waypoints):
        if waypoints.shape[-1] != 3:
            raise ValueError(
                "Navigation observations must have a final dimension of 3 "
                f"[forward, lateral, valid], got {waypoints.shape}."
            )
        flat = waypoints.reshape(*waypoints.shape[:-2], self.input_dim)
        if flat.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} navigation features, "
                f"got {flat.shape[-1]}."
            )
        if not torch.isfinite(flat).all():
            raise ValueError("Navigation observation contains NaN or Inf values.")
        return self.network(flat)

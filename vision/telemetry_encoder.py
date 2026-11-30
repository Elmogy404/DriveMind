import torch
import torch.nn as nn


class TelemetryEncoder(nn.Module):

    def __init__(self, input_dim=6, output_dim=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),

            nn.Linear(64, output_dim),
            nn.ReLU()
        )

        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, telemetry):

        # Validate input dimensions
        if telemetry.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} telemetry features, "
                f"got {telemetry.shape[-1]}"
            )

        # Validate numerical values
        if not torch.isfinite(telemetry).all():
            raise ValueError("Telemetry contains NaN or Inf values.")

        return self.network(telemetry)

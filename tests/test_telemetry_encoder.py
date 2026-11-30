import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import torch
from vision.telemetry_encoder import TelemetryEncoder


def test_telemetry_encoder():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TelemetryEncoder(input_dim=6, output_dim=64).to(device)

    telemetry = torch.randn(4, 6).to(device)

    features = model(telemetry)

    print("Input shape:", telemetry.shape)
    print("Output shape:", features.shape)
    print("Output dtype:", features.dtype)

    assert features.shape == (4, 64)
    assert torch.isfinite(features).all()

    loss = features.mean()
    loss.backward()

    assert model.network[0].weight.grad is not None

    print("Telemetry forward pass: PASSED")
    print("Telemetry backward pass: PASSED")


if __name__ == "__main__":
    test_telemetry_encoder()

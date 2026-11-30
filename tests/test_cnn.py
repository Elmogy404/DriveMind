import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import torch
from vision.cnn_encoder import CNNEncoder


def test_cnn_encoder():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Testing on: {device}")

    model = CNNEncoder(output_dim=512).to(device)

    # Simulate a batch of 4 RGB observations
    dummy_images = torch.rand(4, 9, 84, 84, dtype=torch.float32).to(device)

    # Forward pass
    features = model(dummy_images)

    print("Input shape:", dummy_images.shape)
    print("Output shape:", features.shape)
    print("Output dtype:", features.dtype)

    assert features.shape == (4, 512)
    assert torch.isfinite(features).all()

    # Test backward pass
    loss = features.mean()
    loss.backward()

    assert model.cnn[0].weight.grad is not None

    print("CNN forward pass: PASSED")
    print("CNN backward pass: PASSED")


if __name__ == "__main__":
    test_cnn_encoder()

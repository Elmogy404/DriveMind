import torch
import numpy as np

from gymnasium import spaces
from vision.feature_extractor import DriveMindFeatureExtractor


def test_feature_extractor():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Testing on: {device}")

    # Define MetaDrive observation space
    observation_space = spaces.Dict({
        "image": spaces.Box(
            low=0,
            high=255,
            shape=(84, 84, 3, 3),
            dtype=np.uint8
        ),

        "telemetry": spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(6,),
            dtype=np.float32
        )
    })

    # Initialize feature extractor
    model = DriveMindFeatureExtractor(
        observation_space=observation_space,
        features_dim=256
    ).to(device)

    # Create a batch of 4 observations
    observations = {
        "image": torch.randint(
            0, 256, (4, 84, 84, 3, 3),
            dtype=torch.uint8
        ).to(device),

        "telemetry": torch.rand(
            4, 6,
            dtype=torch.float32
        ).to(device)
    }

    # Forward pass
    features = model(observations)

    print("Image input:", observations["image"].shape)
    print("Telemetry input:", observations["telemetry"].shape)
    print("Extracted features:", features.shape)

    assert features.shape == (4, 256)
    assert torch.isfinite(features).all()

    # Backward pass
    loss = features.mean()
    loss.backward()

    assert model.cnn_encoder.cnn[0].weight.grad is not None
    assert model.telemetry_encoder.network[0].weight.grad is not None
    assert model.fusion.fusion_network[0].weight.grad is not None

    print("Forward pass: PASSED")
    print("CNN gradients: PASSED")
    print("Telemetry gradients: PASSED")
    print("Fusion gradients: PASSED")


if __name__ == "__main__":
    test_feature_extractor()

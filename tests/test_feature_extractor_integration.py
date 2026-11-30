import numpy as np
import torch

from environments import DriveMindEnv
from vision.feature_extractor import DriveMindFeatureExtractor


def test_real_environment():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Testing on: {device}")

    env = DriveMindEnv({
        "num_scenarios": 1,
        "start_seed": 4101
    })

    try:
        # Initialize environment
        obs, info = env.reset()

        print("\nEnvironment initialized successfully")

        # Verify observation
        assert env.observation_space.contains(obs)

        print("Image shape:", obs["image"].shape)
        print("Telemetry shape:", obs["telemetry"].shape)

        # Initialize feature extractor
        extractor = DriveMindFeatureExtractor(
            observation_space=env.observation_space,
            features_dim=256
        ).to(device)

        extractor.eval()

        # Run several simulation steps
        for step in range(3):

            action = np.zeros(
                env.action_space.shape,
                dtype=np.float32
            )

            obs, reward, terminated, truncated, info = env.step(action)

            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)

            print(f"Simulation step {step + 1}: OK")

            if terminated or truncated:
                break

        # Convert real observation into batched tensors
        observations = {
            "image": torch.as_tensor(
                obs["image"],
                dtype=torch.float32,
                device=device
            ).unsqueeze(0),

            "telemetry": torch.as_tensor(
                obs["telemetry"],
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)
        }

        # Extract features
        with torch.no_grad():
            features = extractor(observations)

        print("\nFeature Extraction Results")
        print("Image input:", observations["image"].shape)
        print("Telemetry input:", observations["telemetry"].shape)
        print("Output:", features.shape)

        assert features.shape == (1, 256)
        assert torch.isfinite(features).all()

        print("\nREAL ENVIRONMENT INTEGRATION: PASSED")
        print("Feature Extractor: PASSED")

    finally:
        env.close()
        print("\nEnvironment closed successfully")


if __name__ == "__main__":
    test_real_environment()

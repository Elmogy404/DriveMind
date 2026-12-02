import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from training.config import TrainingConfig
from training_env import create_training_env


def verify_checkpoint():
    config = TrainingConfig()

    model_path = config.checkpoint_dir / "final_model.zip"
    vecnormalize_path = (
        config.checkpoint_dir / "final_vecnormalize.pkl"
    )

    print("=" * 50)
    print("DriveMind Checkpoint Verification")
    print("=" * 50)

    # Check files
    assert model_path.exists(), f"Missing model: {model_path}"
    assert vecnormalize_path.exists(), (
        f"Missing normalization file: {vecnormalize_path}"
    )

    print("\nCheckpoint files found.")

    # Create environment
    env = create_training_env(config)

    try:
        # Load saved normalization statistics
        env = VecNormalize.load(
            str(vecnormalize_path),
            env.venv
        )

        env.training = False
        env.norm_reward = False

        print("VecNormalize loaded successfully.")

        # Load PPO model
        model = PPO.load(
            str(model_path),
            env=env,
            device="cuda"
        )

        print("PPO model loaded successfully.")
        print("Model device:", model.device)
        print("Loaded timesteps:", model.num_timesteps)

        assert model.device.type == "cuda"

        # Reset environment
        obs = env.reset()

        # Predict action
        action, _ = model.predict(
            obs,
            deterministic=True
        )

        print("\nPredicted action:", action)

        assert action.shape == (1, 2)
        assert np.isfinite(action).all()
        assert np.all(action >= -1.0)
        assert np.all(action <= 1.0)

        print("Action validation passed.")

        # Execute one simulation step
        obs, rewards, dones, infos = env.step(action)

        print("Simulation step executed successfully.")
        print("Reward:", rewards)
        print("Done:", dones)

        print("\nCHECKPOINT VERIFICATION PASSED!")

    finally:
        env.close()


if __name__ == "__main__":
    verify_checkpoint()
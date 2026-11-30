import torch

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from training_env import create_training_env, make_env

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from training_env import create_training_env
from vision.feature_extractor import DriveMindFeatureExtractor

import os

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def main():
    print("Creating training environment...")

    env = create_training_env()

    print("Environment created successfully!")

    print("\nInitializing PPO model...")

    model = PPO(
        policy="MultiInputPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        policy_kwargs={
            "features_extractor_class": DriveMindFeatureExtractor,
            "features_extractor_kwargs": {
                "features_dim": 256,
            },
            "net_arch": {
                "pi": [128, 64],
                "vf": [128, 64],
            },
        },
        verbose=1,
        device="auto",
    )

    print("\nPPO model initialized successfully!")

    print("\nStarting short training test...")

    model.learn(total_timesteps=512)

    print("\nTesting prediction...")

    obs = env.reset()
    action, _ = model.predict(obs, deterministic=True)

    print("Original action:", action)

    # Save model and normalization statistics
    print("\nSaving model and VecNormalize...")
    model.save(
        os.path.join(CHECKPOINT_DIR, "drivemind_ppo")
    )

    env.save(
        os.path.join(CHECKPOINT_DIR, "vecnormalize.pkl")
    )

    print("Model saved!")
    print("Normalization statistics saved!")

    env.close()

    # Create a fresh environment
    print("\nCreating fresh environment...")

    base_env = DummyVecEnv([make_env])

    loaded_env = VecNormalize.load(
        os.path.join(CHECKPOINT_DIR, "vecnormalize.pkl"),
        base_env
    )

    loaded_env.training = False
    loaded_env.norm_reward = False

    # Load trained model
    print("\nLoading PPO model...")

    loaded_model = PPO.load(
        os.path.join(CHECKPOINT_DIR, "drivemind_ppo"),
        env=loaded_env
    )

    print("Model loaded successfully!")

    # Test prediction after loading
    print("\nTesting prediction after loading...")

    obs = loaded_env.reset()

    loaded_action, _ = loaded_model.predict(
        obs,
        deterministic=True
    )

    print("Loaded model action:", loaded_action)
    print("Action shape:", loaded_action.shape)

    assert loaded_action.shape == (1, 2)

    print("\nSAVE/LOAD TEST PASSED!")

    loaded_env.close()


if __name__ == "__main__":
    main()

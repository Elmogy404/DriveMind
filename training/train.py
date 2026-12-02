import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

from training.config import TrainingConfig
from training_env import create_training_env
from vision.feature_extractor import DriveMindFeatureExtractor


def train():
    config = TrainingConfig()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = "cuda"

    gpu_name = torch.cuda.get_device_name(0)
    gpu_properties = torch.cuda.get_device_properties(0)
    total_vram = gpu_properties.total_memory / (1024 ** 3)

    print("=" * 50)
    print("DriveMind PPO Training")
    print("=" * 50)

    print(f"\nGPU: {gpu_name}")
    print(f"Total VRAM: {total_vram:.2f} GB")
    print(f"PyTorch CUDA: {torch.version.cuda}")

    config.create_directories()

    final_model_path = config.checkpoint_dir / "final_model.zip"
    final_normalization_path = (
        config.checkpoint_dir / "final_vecnormalize.pkl"
    )

    print("\nInitializing environment...")

    initial_env = create_training_env(config)

    env = initial_env

    try:
        if config.resume_training:
            print("\nResume Training Mode")

            if not final_model_path.exists():
                raise FileNotFoundError(final_model_path)

            if not final_normalization_path.exists():
                raise FileNotFoundError(final_normalization_path)

            # Restore previous observation normalization statistics.
            env = VecNormalize.load(
                str(final_normalization_path),
                initial_env.venv,
            )

            env.training = True

            # Restore PPO weights and optimizer state.
            model = PPO.load(
                str(final_model_path),
                env=env,
                device=device,
            )

            print("Previous checkpoint loaded.")
            print("Previous timesteps:", model.num_timesteps)

        else:
            print("\nNew Training Mode")

            policy_kwargs = {
                "features_extractor_class": DriveMindFeatureExtractor,
                "features_extractor_kwargs": {
                    "features_dim": config.features_dim,
                },
                "net_arch": {
                    "pi": config.policy_network,
                    "vf": config.value_network,
                },
            }

            model = PPO(
                policy="MultiInputPolicy",
                env=env,

                learning_rate=config.learning_rate,
                n_steps=config.n_steps,
                batch_size=config.batch_size,
                n_epochs=config.n_epochs,

                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                clip_range=config.clip_range,
                ent_coef=config.ent_coef,
                vf_coef=config.vf_coef,
                max_grad_norm=config.max_grad_norm,

                policy_kwargs=policy_kwargs,

                tensorboard_log=str(config.tensorboard_dir),

                seed=config.seed,
                device=device,
                verbose=1,
            )

        print("\nPPO initialized.")
        print("Model device:", model.device)

        if model.device.type != "cuda":
            raise RuntimeError(
                f"Expected CUDA, got {model.device}"
            )

        checkpoint_callback = CheckpointCallback(
            save_freq=max(
                config.checkpoint_frequency // config.num_envs,
                1
            ),
            save_path=str(config.checkpoint_dir),
            name_prefix=config.experiment_name,
            save_vecnormalize=True,
            verbose=1,
        )

        print("\nStarting training...")
        print("Additional timesteps:", config.total_timesteps)

        model.learn(
            total_timesteps=config.total_timesteps,
            callback=checkpoint_callback,
            tb_log_name=config.experiment_name,
            reset_num_timesteps=not config.resume_training,
        )

        print("\nTraining completed!")

        model.save(str(final_model_path))
        env.save(str(final_normalization_path))

        print("\nFinal model saved:", final_model_path)
        print("Normalization saved:", final_normalization_path)

        print("Total trained timesteps:", model.num_timesteps)

    finally:
        env.close()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)

            print("\nGPU Memory Summary:")
            print(f"Allocated VRAM: {allocated:.2f} GB")
            print(f"Reserved VRAM: {reserved:.2f} GB")

        print("\nEnvironment closed.")


if __name__ == "__main__":
    train()
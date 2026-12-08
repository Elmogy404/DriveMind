from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from environments import DriveMindEnv
from training.config import TrainingConfig
from vision.contract import PPO_IMAGE_SHAPE


def make_env(config=None):
    if config is None:
        config = TrainingConfig()

    def _init():
        env = DriveMindEnv({
            "num_scenarios": config.num_scenarios,
            "start_seed": config.start_seed,
            "store_map": config.store_map,
            "map_region_size": config.map_region_size,
            "horizon": config.horizon,
        }, idle_penalty=config.idle_penalty,
           idle_speed_threshold=config.idle_speed_threshold,
           route_progress_reward=config.route_progress_reward,
           speed_min_kmh=config.speed_min_kmh,
           speed_target_kmh=config.speed_target_kmh,
           speed_target_reward=config.speed_target_reward,
           speed_min_penalty=config.speed_min_penalty)

        image_shape = tuple(env.observation_space["image"].shape)
        if image_shape != PPO_IMAGE_SHAPE:
            env.close()
            raise ValueError(
                f"PPO training is locked to image shape {PPO_IMAGE_SHAPE}, "
                f"but the environment produced {image_shape}. Change "
                "vision.contract.PPO_IMAGE_SHAPE only together with the CNN "
                "and retrain the model."
            )

        return env

    return _init


def create_training_venv(config=None):
    """Create the raw vectorized training env without VecNormalize.

    Keeping the raw env separate lets the chunked trainer stop all MetaDrive
    renderers before evaluation, then reopen a fresh vector env and restore the
    saved observation normalization statistics.
    """
    if config is None:
        config = TrainingConfig()

    env_fns = [
        make_env(config)
        for _ in range(config.num_envs)
    ]

    if config.num_envs == 1:
        return DummyVecEnv(env_fns)

    # One MetaDrive instance per worker process. "spawn" matches the
    # benchmark configuration that is known to work on WSL2.
    return SubprocVecEnv(env_fns, start_method="spawn")


def create_training_env(config=None):
    if config is None:
        config = TrainingConfig()

    vec_env = create_training_venv(config)

    env = VecNormalize(
        vec_env,
        training=True,
        norm_obs=config.normalize_observations,
        norm_reward=config.normalize_rewards,
        norm_obs_keys=["telemetry"],
        clip_obs=config.clip_obs,
        epsilon=1e-8,
    )

    return env


if __name__ == "__main__":
    import numpy as np

    config = TrainingConfig()
    env = create_training_env(config)

    try:
        obs = env.reset()

        print("Starting telemetry normalization test...")

        for step in range(100):
            action = np.stack([
                env.action_space.sample()
                for _ in range(config.num_envs)
            ])

            obs, rewards, dones, infos = env.step(action)

            if step % 20 == 0:
                print(f"\nStep: {step}")
                print("Normalized telemetry:", obs["telemetry"])
                print("Running mean:", env.obs_rms["telemetry"].mean)
                print("Running variance:", env.obs_rms["telemetry"].var)

        print("\nNormalization test completed!")

    finally:
        env.close()

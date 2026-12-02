from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environments import DriveMindEnv
from training.config import TrainingConfig


def make_env(config=None):
    if config is None:
        config = TrainingConfig()

    def _init():
        return DriveMindEnv({
            "num_scenarios": config.num_scenarios,
            "start_seed": config.start_seed,
        })

    return _init


def create_training_env(config=None):
    if config is None:
        config = TrainingConfig()

    vec_env = DummyVecEnv([
        make_env(config)
        for _ in range(config.num_envs)
    ])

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
            action = np.array(
                [env.action_space.sample()],
                dtype=np.float32
            )

            obs, rewards, dones, infos = env.step(action)

            if step % 20 == 0:
                print(f"\nStep: {step}")
                print("Normalized telemetry:", obs["telemetry"])
                print("Running mean:", env.obs_rms["telemetry"].mean)
                print("Running variance:", env.obs_rms["telemetry"].var)

        print("\nNormalization test completed!")

    finally:
        env.close()
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environments import DriveMindEnv


def make_env():
    return DriveMindEnv(
        {
            "num_scenarios": 1,
            "start_seed": 4101,
        }
    )


def create_training_env():
    vec_env = DummyVecEnv([make_env])

    env = VecNormalize(
        vec_env,
        training=True,
        norm_obs=True,
        norm_reward=False,
        norm_obs_keys=["telemetry"],
        clip_obs=10.0,
        epsilon=1e-8,
    )

    return env


if __name__ == "__main__":
    env = create_training_env()

    try:
        obs = env.reset()

        print("Starting telemetry normalization test...")

        for step in range(100):
            import numpy as np

            action = np.array([env.action_space.sample()], dtype=np.float32)
            obs, rewards, dones, infos = env.step(action)

            if step % 20 == 0:
                print(f"\nStep: {step}")
                print("Normalized telemetry:", obs["telemetry"])
                print("Running mean:", env.obs_rms["telemetry"].mean)
                print("Running variance:", env.obs_rms["telemetry"].var)

        print("\nFinal normalization statistics:")
        print("Mean:", env.obs_rms["telemetry"].mean)
        print("Variance:", env.obs_rms["telemetry"].var)

        print("\nNormalization test completed!")

    finally:
        env.close()

import numpy as np

from environments import DriveMindEnv


def inspect_telemetry():

    env = DriveMindEnv({
        "num_scenarios": 1,
        "start_seed": 4101
    })

    telemetry_samples = []

    try:
        obs, info = env.reset()

        for step in range(2000):

            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)

            telemetry_samples.append(
                obs["telemetry"].copy()
            )

            if terminated or truncated:
                obs, info = env.reset()

        data = np.asarray(telemetry_samples)

        names = [
            "Speed",
            "Steering",
            "Yaw Rate",
            "Previous Steering",
            "Previous Throttle/Brake",
            "Acceleration"
        ]

        print("\nTelemetry Statistics\n")

        for i, name in enumerate(names):

            values = data[:, i]

            print(f"\n{name}")
            print(f"Min:    {values.min():.4f}")
            print(f"Max:    {values.max():.4f}")
            print(f"Mean:   {values.mean():.4f}")
            print(f"Std:    {values.std():.4f}")

        print("\nTotal samples:", len(data))

    finally:
        env.close()


if __name__ == "__main__":
    inspect_telemetry()

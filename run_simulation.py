import argparse
import time
import numpy as np

import sys
from pathlib import Path

METADRIVE_SOURCE = Path(__file__).resolve().parent / "metadrive"
sys.path.insert(0, str(METADRIVE_SOURCE))

from metadrive import MetaDriveEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--traffic-density", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument(
        "--action-mode", choices=["random", "straight"], default="random"
    )
    args = parser.parse_args()

    config = {
        "use_render": not args.no_render,
        "num_scenarios": 10,
        "traffic_density": args.traffic_density,
        "start_seed": args.seed,
    }

    env = MetaDriveEnv(config)
    total_reward = 0.0
    started = time.perf_counter()

    try:
        obs, info = env.reset()

        print("MetaDrive started!")
        print("Observation shape:", getattr(obs, "shape", None))
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)

        for step in range(1, args.steps + 1):
            if args.action_mode == "random":
                action = env.action_space.sample()
            else:
                action = np.array([0.0, 0.5], dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)

            if step % 100 == 0:
                print(
                    f"Step: {step} | Reward: {reward:.3f} | "
                    f"Total: {total_reward:.3f}"
                )

            if terminated or truncated:
                print(f"Episode ended at step {step}")
                obs, info = env.reset()

    finally:
        env.close()
        elapsed = time.perf_counter() - started
        print("Simulation closed.")
        print(f"Total reward: {total_reward:.3f}")
        print(f"Elapsed time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()

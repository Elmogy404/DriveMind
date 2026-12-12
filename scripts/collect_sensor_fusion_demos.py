"""Collect camera + lidar demonstrations from MetaDrive's lidar expert.

The saved observations are the v3 sensor-fusion contract and the labels are the
expert actions after the same speed governor used for deployment.  These
demonstrations are used to behaviour-clone a v3 policy before optional PPO
fine-tuning.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from environments import DriveMindEnv
from evaluation.evaluate_ppo import apply_speed_governor
from metadrive.examples import expert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--start-seed", type=int, default=4101)
    parser.add_argument("--num-scenarios", type=int, default=10_000)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--map-region-size", type=int, default=1024)
    parser.add_argument("--speed-governor-mps", type=float, default=6.39)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/sensor_fusion_expert"),
    )
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = DriveMindEnv(
        {
            "num_scenarios": args.num_scenarios,
            "start_seed": args.start_seed,
            "map_region_size": args.map_region_size,
            "horizon": args.horizon,
        },
        navigation_observation=True,
        lidar_observation=True,
        lidar_num_lasers=60,
        lidar_distance_m=50.0,
        reward_version="v2",
    )
    total_steps = 0
    started = time.time()
    try:
        for episode in range(args.episodes):
            scenario_index = int(rng.integers(0, args.num_scenarios))
            obs, _info = env.reset(options={"scenario_index": scenario_index})
            images = []
            telemetry = []
            navigation = []
            lidar = []
            actions = []
            steps = 0
            while True:
                expert_action = np.clip(
                    np.asarray(
                        expert(env._env.agent, deterministic=True),
                        dtype=np.float32,
                    ).reshape(-1),
                    -1.0,
                    1.0,
                )
                if args.speed_governor_mps > 0:
                    expert_action = apply_speed_governor(
                        expert_action,
                        speed_mps=float(obs["telemetry"][0]),
                        cap_mps=args.speed_governor_mps,
                    )
                images.append(obs["image"])
                telemetry.append(obs["telemetry"])
                navigation.append(obs["navigation"])
                lidar.append(obs["lidar"])
                actions.append(expert_action)
                obs, _reward, terminated, truncated, info = env.step(
                    expert_action
                )
                steps += 1
                if terminated or truncated:
                    break

            success = bool(info.get("arrive_dest", False))
            route = float(info.get("route_completion", 0.0))
            if success:
                reason = "success"
            elif info.get("crash"):
                reason = "collision"
            elif info.get("out_of_road"):
                reason = "out_of_road"
            elif truncated:
                reason = "timeout"
            else:
                reason = "unknown"
            path = args.output_dir / f"episode_{episode:04d}.npz"
            np.savez(
                path,
                image=np.asarray(images, dtype=np.uint8),
                telemetry=np.asarray(telemetry, dtype=np.float32),
                navigation=np.asarray(navigation, dtype=np.float32),
                lidar=np.asarray(lidar, dtype=np.float32),
                action=np.asarray(actions, dtype=np.float32),
                success=np.asarray(success),
                route_completion=np.asarray(route, dtype=np.float32),
                termination_reason=np.asarray(reason),
            )
            total_steps += steps
            print(
                f"[{episode + 1}/{args.episodes}] scenario={scenario_index} "
                f"steps={steps} success={success} route={route:.3f} "
                f"reason={reason} total={total_steps} "
                f"elapsed={time.time() - started:.0f}s"
            )
    finally:
        env.close()

    print(f"Saved {args.episodes} episodes / {total_steps} steps to {args.output_dir}")


if __name__ == "__main__":
    main()

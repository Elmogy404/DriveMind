"""Collect 275-d privileged expert demonstrations for observation v4.

Each episode stores the corrected MetaDrive ``LidarStateObservation`` vector
(275 floats) and the speed-governed expert action applied at that state.  The
dataset is used to behaviour-clone a learned MLP student.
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
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=4101)
    parser.add_argument("--num-scenarios", type=int, default=10_000)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--map-region-size", type=int, default=1024)
    parser.add_argument("--speed-governor-mps", type=float, default=6.39)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/expert_v4"),
    )
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    total_pool = int(args.num_scenarios)
    if args.episodes <= total_pool:
        scenario_indices = rng.choice(total_pool, size=args.episodes, replace=False)
    else:
        scenario_indices = rng.integers(0, total_pool, size=args.episodes)

    env = DriveMindEnv(
        {
            "num_scenarios": args.num_scenarios,
            "start_seed": args.start_seed,
            "map_region_size": args.map_region_size,
            "horizon": args.horizon,
        },
        reward_version="v2",
        expert_observation=True,
        speed_governor_mps=args.speed_governor_mps,
    )

    total_steps = 0
    successes = 0
    started = time.time()
    try:
        for episode in range(args.episodes):
            scenario_index = int(scenario_indices[episode])
            obs, _info = env.reset(
                seed=args.start_seed + scenario_index,
                options={"scenario_index": scenario_index},
            )
            observations = []
            actions = []
            speeds = []
            steps = 0
            while True:
                action = np.asarray(
                    expert(env._env.agent, deterministic=True),
                    dtype=np.float32,
                ).reshape(-1)
                action = np.clip(action, -1.0, 1.0)
                speed = float(env._get_vehicle().speed)
                if args.speed_governor_mps > 0:
                    action = apply_speed_governor(
                        action,
                        speed_mps=speed,
                        cap_mps=float(args.speed_governor_mps),
                    )
                observations.append(np.asarray(obs, dtype=np.float32).copy())
                actions.append(action.astype(np.float32))
                speeds.append(speed)
                obs, _reward, terminated, truncated, info = env.step(action)
                steps += 1
                if terminated or truncated:
                    break

            success = bool(info.get("arrive_dest", False))
            route = float(info.get("route_completion") or 0.0)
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

            path = args.output_dir / f"episode_{episode:05d}.npz"
            np.savez_compressed(
                path,
                observation=np.asarray(observations, dtype=np.float32),
                action=np.asarray(actions, dtype=np.float32),
                speed_mps=np.asarray(speeds, dtype=np.float32),
                success=np.asarray(success),
                route_completion=np.asarray(route, dtype=np.float32),
                termination_reason=np.asarray(reason),
                scenario_index=np.asarray(scenario_index),
                metadrive_seed=np.asarray(args.start_seed + scenario_index),
            )
            total_steps += steps
            successes += int(success)
            print(
                f"[{episode + 1}/{args.episodes}] "
                f"scenario={scenario_index} seed={args.start_seed + scenario_index} "
                f"steps={steps} success={success} route={route:.3f} "
                f"reason={reason} total={total_steps} "
                f"elapsed={time.time() - started:.0f}s",
                flush=True,
            )
    finally:
        env.close()

    print(
        f"Saved {args.episodes} episodes / {total_steps} steps to {args.output_dir} "
        f"({successes}/{args.episodes} successful) in {time.time() - started:.1f}s"
    )


if __name__ == "__main__":
    main()

"""Evaluate MetaDrive's built-in lidar expert with a speed governor.

This is a privileged lidar/state policy, not the camera-only DriveMind PPO
model.  It is useful as a high-performance reference and as a teacher for
future behaviour cloning.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from environments import DriveMindEnv
from evaluation.evaluate_ppo import apply_speed_governor, observation_speed_mps
from metadrive.examples import expert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--map-region-size", type=int, default=1024)
    parser.add_argument("--speed-governor-mps", type=float, default=6.39)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/results/metadrive_expert"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.start_seed, args.start_seed + args.episodes))
    env = DriveMindEnv(
        {
            "num_scenarios": len(seeds),
            "start_seed": seeds[0],
            "map_region_size": args.map_region_size,
            "horizon": args.horizon,
        },
        reward_version="v2",
        expert_observation=True,
    )
    rows = []
    try:
        for index, seed in enumerate(seeds):
            obs, info = env.reset(options={"scenario_index": index})
            speeds = []
            steps = 0
            while True:
                action = np.clip(
                    expert(env._env.agent, deterministic=True), -1.0, 1.0
                ).astype(np.float32)
                if args.speed_governor_mps > 0:
                    action = apply_speed_governor(
                        action,
                        speed_mps=observation_speed_mps(env, obs),
                        cap_mps=args.speed_governor_mps,
                    )
                obs, _reward, terminated, truncated, info = env.step(action)
                steps += 1
                speeds.append(observation_speed_mps(env, obs))
                if terminated or truncated:
                    break

            success = bool(info.get("arrive_dest"))
            collision = bool(
                info.get("crash")
                or info.get("crash_vehicle")
                or info.get("crash_object")
            )
            out_of_road = bool(info.get("out_of_road"))
            if success:
                reason = "success"
            elif collision:
                reason = "collision"
            elif out_of_road:
                reason = "out_of_road"
            elif info.get("max_step"):
                reason = "max_step"
            else:
                reason = "unknown"
            row = {
                "episode": index + 1,
                "metadrive_seed": seed,
                "route_completion": float(info.get("route_completion") or 0.0),
                "success": success,
                "collision": collision,
                "out_of_road": out_of_road,
                "termination_reason": reason,
                "episode_length": steps,
                "mean_speed_mps": statistics.fmean(speeds),
                "max_speed_mps": max(speeds),
            }
            rows.append(row)
            print(
                f"[{index + 1}/{len(seeds)}] seed={seed} "
                f"route={row['route_completion']:.3f} reason={reason} "
                f"steps={steps} speed={row['mean_speed_mps']:.2f}"
            )
    finally:
        env.close()

    with (args.output_dir / "evaluation_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "metadata": {
            "policy": "metadrive_builtin_lidar_expert",
            "n_eval_episodes": len(rows),
            "start_seed": args.start_seed,
            "horizon": args.horizon,
            "speed_governor_mps": args.speed_governor_mps,
            "note": (
                "Privileged lidar/state expert, not the camera-only DriveMind "
                "PPO policy."
            ),
        },
        "metrics": {
            "episode_length": statistics.fmean(r["episode_length"] for r in rows),
            "mean_speed_mps": statistics.fmean(r["mean_speed_mps"] for r in rows),
            "max_speed_mps": statistics.fmean(r["max_speed_mps"] for r in rows),
            "route_completion": statistics.fmean(
                r["route_completion"] for r in rows
            ),
            "success_rate": sum(r["success"] for r in rows) / len(rows),
            "collision_rate": sum(r["collision"] for r in rows) / len(rows),
            "out_of_road_rate": sum(r["out_of_road"] for r in rows) / len(rows),
            "termination_reason_counts": dict(
                Counter(r["termination_reason"] for r in rows)
            ),
        },
    }
    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    metrics = summary["metrics"]
    report = [
        "MetaDrive lidar expert + speed governor",
        "--------------------------------------",
        f"Episodes: {len(rows)} seeds {seeds[0]}..{seeds[-1]}",
        f"Speed governor: {args.speed_governor_mps} m/s",
        f"Route completion: {metrics['route_completion']:.1%}",
        f"Success rate: {metrics['success_rate']:.1%}",
        f"Collision rate: {metrics['collision_rate']:.1%}",
        f"Out-of-road rate: {metrics['out_of_road_rate']:.1%}",
        f"Mean speed: {metrics['mean_speed_mps']:.2f} m/s",
        f"Termination reasons: {metrics['termination_reason_counts']}",
        "",
        "This is MetaDrive's built-in privileged lidar expert, not the",
        "camera-only DriveMind PPO model.",
    ]
    (args.output_dir / "evaluation_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

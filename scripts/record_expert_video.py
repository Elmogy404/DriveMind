"""Record a top-down video of the 85%-success lidar expert controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from environments import DriveMindEnv
from evaluation.evaluate_ppo import apply_speed_governor
from metadrive.examples import expert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--map-region-size", type=int, default=1024)
    parser.add_argument("--speed-governor-mps", type=float, default=6.39)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "evaluation/videos/metadrive_expert_gov23_seed100000.mp4"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = DriveMindEnv(
        {
            "num_scenarios": 1,
            "start_seed": args.seed,
            "map_region_size": args.map_region_size,
            "horizon": args.horizon,
        }
    )
    writer = None
    try:
        obs, info = env.reset(options={"scenario_index": 0})
        text = {
            "Controller": "MetaDrive lidar expert + 23 km/h governor",
            "Seed": str(args.seed),
            "Speed": "0.0 m/s",
            "Route": "0%",
        }
        frame = env._env.render(
            mode="topdown",
            text=text,
            screen_record=True,
            window=False,
            screen_size=(args.width, args.height),
            film_size=(3000, 3000),
            scaling=5,
            target_agent_heading_up=True,
            draw_target_vehicle_trajectory=True,
        )
        if frame is None:
            raise RuntimeError("Top-down renderer returned no frame")
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(args.output), fourcc, float(args.fps), (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {args.output}")
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        steps = 0
        while True:
            action = np.clip(
                expert(env._env.agent, deterministic=True), -1.0, 1.0
            ).astype(np.float32)
            if args.speed_governor_mps > 0:
                action = apply_speed_governor(
                    action,
                    speed_mps=float(obs["telemetry"][0]),
                    cap_mps=args.speed_governor_mps,
                )
            obs, _reward, terminated, truncated, info = env.step(action)
            steps += 1
            route = float(info.get("route_completion") or 0.0)
            frame = env._env.render(
                mode="topdown",
                text={
                    "Controller": "MetaDrive lidar expert + 23 km/h governor",
                    "Seed": str(args.seed),
                    "Step": str(steps),
                    "Speed": f"{float(obs['telemetry'][0]):.1f} m/s",
                    "Route": f"{route:.0%}",
                },
            )
            if frame is not None:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if terminated or truncated:
                break
        success = bool(info.get("arrive_dest"))
        print(
            f"Recorded seed={args.seed} steps={steps} "
            f"success={success} route={float(info.get('route_completion') or 0.0):.3f} "
            f"video={args.output}"
        )
    finally:
        if writer is not None:
            writer.release()
        env.close()


if __name__ == "__main__":
    main()

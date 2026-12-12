"""Record a first-person 3D video of the 85%-success lidar expert controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from environments import DriveMindEnv
from evaluation.evaluate_ppo import apply_speed_governor
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.examples import expert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--map-region-size", type=int, default=1024)
    parser.add_argument("--speed-governor-mps", type=float, default=6.39)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4"
        ),
    )
    return parser.parse_args()


def draw_overlay(
    frame: np.ndarray,
    *,
    seed: int,
    step: int,
    speed_mps: float,
    route: float,
) -> np.ndarray:
    lines = [
        "MetaDrive lidar expert + 23 km/h governor",
        f"Seed {seed}  |  Step {step}",
        f"Speed {speed_mps:.1f} m/s  |  Route {route:.0%}",
    ]
    for index, line in enumerate(lines):
        y = 32 + index * 30
        cv2.putText(
            frame,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return frame


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = DriveMindEnv(
        {
            "num_scenarios": 1,
            "start_seed": args.seed,
            "map_region_size": args.map_region_size,
            "horizon": args.horizon,
            "stack_size": 1,
            "sensors": {"rgb_camera": (RGBCamera, args.width, args.height)},
            "vehicle_config": {"image_source": "rgb_camera"},
        }
    )
    writer = None
    try:
        obs, info = env.reset(options={"scenario_index": 0})
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(args.fps),
            (args.width, args.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {args.output}")

        frame = draw_overlay(
            obs["image"][..., 0].copy(),
            seed=args.seed,
            step=0,
            speed_mps=float(obs["telemetry"][0]),
            route=float(info.get("route_completion") or 0.0),
        )
        writer.write(frame)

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
            frame = draw_overlay(
                obs["image"][..., 0].copy(),
                seed=args.seed,
                step=steps,
                speed_mps=float(obs["telemetry"][0]),
                route=route,
            )
            writer.write(frame)
            if args.max_steps and steps >= args.max_steps:
                break
            if terminated or truncated:
                break

        success = bool(info.get("arrive_dest"))
        print(
            f"Recorded 3D seed={args.seed} steps={steps} "
            f"success={success} "
            f"route={float(info.get('route_completion') or 0.0):.3f} "
            f"video={args.output}"
        )
    finally:
        if writer is not None:
            writer.release()
        env.close()


if __name__ == "__main__":
    main()

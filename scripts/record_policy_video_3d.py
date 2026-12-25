"""Record a first-person 3D video of a trained DriveMind PPO policy."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environments.rl_v5_env import RLV5Env
from environments.rl_v6_env import RLV6Env
from environments.rl_v7_env import RLV7Env
from environments.rl_v8_env import RLV8Env
from evaluation.evaluate_ppo import (
    apply_aeb,
    apply_speed_governor,
    front_lidar_distance_m,
    resolve_device,
)
from metadrive.component.sensors.rgb_camera import RGBCamera
from training.config import TrainingConfig
from training_env import _reward_v3_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vecnormalize", type=Path, required=True)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--num-scenarios", type=int, default=20)
    parser.add_argument("--scenario-index", type=int, default=3)
    parser.add_argument("--runtime-seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--camera-view",
        choices=("first", "third"),
        default="first",
        help="first = front camera; third = chase camera behind the ego vehicle.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--speed-governor-mps", type=float, default=None)
    parser.add_argument("--aeb-distance-m", type=float, default=None)
    parser.add_argument("--aeb-ttc-s", type=float, default=1.5)
    parser.add_argument("--aeb-brake-throttle", type=float, default=-0.8)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def draw_overlay(
    frame: np.ndarray,
    *,
    title: str,
    seed: int,
    step: int,
    speed_mps: float,
    route: float,
    action: np.ndarray,
) -> np.ndarray:
    lines = [
        title,
        f"Seed {seed}  |  Step {step}",
        f"Speed {speed_mps:.1f} m/s  |  Route {route:.0%}",
        f"Action steer {action[0]:+.2f}  throttle {action[1]:+.2f}",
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


def build_env(
    config: TrainingConfig,
    start_seed: int,
    num_scenarios: int,
    width: int,
    height: int,
    title: str,
):
    env_config = {
        "num_scenarios": num_scenarios,
        "start_seed": start_seed,
        "store_map": False,
        "map_region_size": config.eval_map_region_size,
        "horizon": config.horizon,
        "sensors": {
            "rgb_camera": (RGBCamera, 84, 84),
            "video_camera": (RGBCamera, width, height),
        },
        "vehicle_config": {"image_source": "rgb_camera"},
    }
    kwargs = dict(
        reward_version=config.reward_version,
        reward_v3_config=(
            _reward_v3_config(config) if config.reward_version == "v3" else None
        ),
        waypoint_scale_m=config.waypoint_scale_m,
        speed_governor_mps=config.training_speed_governor_mps,
    )
    if config.observation_version in ("v7", "v8"):
        env_cls = RLV8Env if config.observation_version == "v8" else RLV7Env
        return env_cls(
            env_config,
            lidar_num_lasers=config.lidar_num_lasers,
            lidar_distance_m=config.lidar_distance_m,
            **kwargs,
        )
    if config.observation_version == "v6":
        return RLV6Env(env_config, **kwargs)
    if config.observation_version == "v5":
        return RLV5Env(env_config, **kwargs)
    raise ValueError(
        f"Unsupported observation version for video: {config.observation_version!r}"
    )


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = TrainingConfig.load_json(args.config_json)
    device = resolve_device(args.device)
    start_seed = args.start_seed
    num_scenarios = args.num_scenarios
    scenario_index = args.scenario_index
    random.seed(args.runtime_seed)
    np.random.seed(args.runtime_seed)
    torch.manual_seed(args.runtime_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.runtime_seed)
    title = (
        f"DriveMind {config.observation_version} policy "
        f"({args.model.parent.name}/{args.model.name})"
    )
    if scenario_index < 0 or scenario_index >= num_scenarios:
        raise ValueError(
            f"scenario_index must be in [0, {num_scenarios}), got {scenario_index}"
        )
    metadrive_seed = start_seed + scenario_index
    env = build_env(
        config, start_seed, num_scenarios, args.width, args.height, title
    )
    venv = DummyVecEnv([lambda: env])
    raw_env = venv.envs[0]
    vec_normalize = None
    writer = None
    try:
        vec_normalize = VecNormalize.load(str(args.vecnormalize), venv)
        vec_normalize.training = False
        vec_normalize.norm_reward = False
        model = PPO.load(str(args.model), device=device)
        model.policy.set_training_mode(False)

        obs, info = raw_env.reset(
            seed=metadrive_seed,
            options={"scenario_index": scenario_index},
        )
        video_sensor = raw_env._env.engine.get_sensor("video_camera")
        if args.camera_view == "third":
            vehicle = raw_env._get_vehicle()
            # MetaDrive vehicle local +Y is forward; place the camera 7.5 m
            # behind and 3.2 m above the origin, pitched down toward the car.
            video_sensor.track(
                vehicle.origin,
                (0.0, -7.5, 3.2),
                (0.0, -10.0, 0.0),
            )
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(args.fps),
            (args.width, args.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {args.output}")

        action = np.zeros(2, dtype=np.float32)
        frame = video_sensor.perceive(to_float=False)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        draw_overlay(
            frame,
            title=title,
            seed=metadrive_seed,
            step=0,
            speed_mps=float(obs["telemetry"][0]),
            route=float(info.get("route_completion") or 0.0),
            action=action,
        )
        writer.write(frame)

        steps = 0
        terminated = truncated = False
        last_info = info
        while True:
            normalized_obs = vec_normalize.normalize_obs(obs)
            action, _ = model.predict(normalized_obs, deterministic=True)
            action = np.clip(
                np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0
            )
            if args.speed_governor_mps is not None:
                action = apply_speed_governor(
                    action,
                    speed_mps=float(obs["telemetry"][0]),
                    cap_mps=float(args.speed_governor_mps),
                )
            if args.aeb_distance_m is not None:
                front_distance = front_lidar_distance_m(
                    raw_env,
                    num_lasers=int(config.lidar_num_lasers),
                    half_angle_deg=18.0,
                    perceive_distance_m=max(
                        20.0, float(args.aeb_distance_m) * 3.0
                    ),
                )
                action = apply_aeb(
                    action,
                    front_distance_m=front_distance,
                    speed_mps=float(obs["telemetry"][0]),
                    distance_m=float(args.aeb_distance_m),
                    ttc_s=float(args.aeb_ttc_s),
                    brake_throttle=float(args.aeb_brake_throttle),
                )
            obs, _reward, terminated, truncated, last_info = raw_env.step(action)
            steps += 1
            route = float(last_info.get("route_completion") or 0.0)
            frame = video_sensor.perceive(to_float=False)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            draw_overlay(
                frame,
                title=title,
                seed=metadrive_seed,
                step=steps,
                speed_mps=float(obs["telemetry"][0]),
                route=route,
                action=action,
            )
            writer.write(frame)
            if args.max_steps and steps >= args.max_steps:
                break
            if terminated or truncated:
                break

        print(
            f"Recorded video seed={metadrive_seed} steps={steps} "
            f"terminated={terminated} truncated={truncated} "
            f"success={bool(last_info.get('arrive_dest'))} "
            f"route={float(last_info.get('route_completion') or 0.0):.3f} "
            f"output={args.output}"
        )
    finally:
        if writer is not None:
            writer.release()
        if vec_normalize is not None:
            vec_normalize.close()
        else:
            venv.close()


if __name__ == "__main__":
    main()

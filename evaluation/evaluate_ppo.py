"""Evaluate a trained DriveMind PPO checkpoint on held-out MetaDrive scenarios.

This script deliberately uses one MetaDrive environment at a time.  It does not
use SubprocVecEnv or any other multiprocessing, because the WSL2 memory limit on
the target machine cannot support several MetaDrive instances.

The model is always evaluated with the VecNormalize statistics that were saved
next to it.  The VecNormalize object is used only as an observation-normalizing
container: its statistics are never updated during evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Keep the process single-threaded on the 4-vCPU WSL2 machine.  This must be
# done before importing NumPy/PyTorch for the thread-limit variables to apply.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environments import DriveMindEnv
from environments.expert_observation import EXPERT_OBSERVATION_DIM
from environments.navigation_planner import (
    NAV_PLANNER_DIM,
    NAV_PLANNER_FEATURE_NAMES,
)
from environments.obstacle_observation import (
    OBSTACLE_FEATURE_DIM,
    OBSTACLE_FEATURE_NAMES,
)
from environments.lead_vehicle_observation import (
    LEAD_VEHICLE_DIM,
    LEAD_VEHICLE_FEATURE_NAMES,
)
from environments.rl_observation import (
    V5_GPS_IMU_DIM,
    V5_TRAFFIC_LIGHT_DIM,
    V5_WAYPOINT_SHAPE,
)
from training.config import TrainingConfig
from training_env import make_env
from vision.contract import (
    PPO_IMAGE_SHAPE,
    PPO_LIDAR_SHAPE,
    PPO_NAVIGATION_SHAPE,
    PPO_TELEMETRY_DIM,
    PPO_TELEMETRY_DIM_V2,
)

DEFAULT_MODEL = (
    PROJECT_ROOT
    / "checkpoints"
    / "ppo_vision_telemetry_uint8"
    / "final_model.zip"
)
DEFAULT_VECNORMALIZE = (
    PROJECT_ROOT
    / "checkpoints"
    / "ppo_vision_telemetry_uint8"
    / "final_vecnormalize.pkl"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

# The training run used these in TrainingConfig; they are used only to verify
# that the evaluation seed range is disjoint from the training scenarios.
TRAIN_START_SEED = TrainingConfig().start_seed
TRAIN_NUM_SCENARIOS = TrainingConfig().num_scenarios

TERMINATION_METRIC_KEYS = (
    "success",
    "collision",
    "out_of_road",
    "route_completion",
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a DriveMind PPO checkpoint with saved VecNormalize "
            "statistics on held-out MetaDrive scenarios."
        )
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the PPO checkpoint (.zip).",
    )
    parser.add_argument(
        "--vecnormalize",
        type=Path,
        default=DEFAULT_VECNORMALIZE,
        help="Path to the saved VecNormalize statistics (.pkl).",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help=(
            "Optional run_config.json snapshot written during training. "
            "Restores reward coefficients, lidar/waypoint settings and speed "
            "governor so evaluation uses the exact training configuration."
        ),
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes (default: 100).",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=100_000,
        help=(
            "Start of the held-out evaluation seed range.  Episode i uses "
            "start_seed + i as its MetaDrive scenario seed (default: 100000)."
        ),
    )
    parser.add_argument(
        "--train-start-seed",
        type=int,
        default=None,
        help="First seed used during training, for overlap validation.",
    )
    parser.add_argument(
        "--train-num-scenarios",
        type=int,
        default=None,
        help="Number of scenarios used during training, for overlap validation.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of using deterministic predictions.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Python/NumPy/PyTorch seed used for stochastic prediction (default: 0).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device for model inference (default: auto).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help=(
            "Optional per-episode step cap for smoke tests.  0 means no cap; "
            "use the environment's own horizon."
        ),
    )
    parser.add_argument(
        "--speed-governor-mps",
        type=float,
        default=None,
        help=(
            "Optional inference-time speed ceiling in m/s. When the ego is "
            "faster than this, the model throttle is clipped and braking is "
            "applied proportionally. Steering is never modified. This is an "
            "external safety layer, not part of the trained policy."
        ),
    )
    parser.add_argument(
        "--steering-assist-weight",
        type=float,
        default=0.0,
        help=(
            "Blend weight in [0, 1] for a route-waypoint steering assist. "
            "0 keeps the PPO steering unchanged."
        ),
    )
    parser.add_argument(
        "--steering-assist-gain",
        type=float,
        default=2.0,
        help="Gain applied to the route-waypoint steering angle (default: 2).",
    )
    parser.add_argument(
        "--aeb-distance-m",
        type=float,
        default=None,
        help=(
            "Optional automatic emergency braking distance in metres. When a "
            "front lidar return is closer than this, throttle is overridden "
            "with --aeb-brake-throttle."
        ),
    )
    parser.add_argument(
        "--aeb-ttc-s",
        type=float,
        default=1.2,
        help=(
            "Also brake when the front lidar distance divided by speed is "
            "below this time-to-collision threshold (default: 1.2 s)."
        ),
    )
    parser.add_argument(
        "--aeb-brake-throttle",
        type=float,
        default=-0.8,
        help="Throttle override used by emergency braking (default: -0.8).",
    )
    parser.add_argument(
        "--aeb-num-lasers",
        type=int,
        default=60,
        help="Lidar lasers used by the emergency-braking layer (default: 60).",
    )
    parser.add_argument(
        "--aeb-half-angle-deg",
        type=float,
        default=18.0,
        help="Front half-angle covered by emergency braking (default: 18).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help=(
            "MetaDrive episode horizon in agent decisions. Defaults to the "
            "value in --config-json (or TrainingConfig().horizon)."
        ),
    )
    parser.add_argument(
        "--observation-version",
        choices=("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"),
        default=None,
        help=(
            "Observation contract used by the checkpoint. Defaults to "
            "--config-json or v1."
        ),
    )
    parser.add_argument(
        "--reward-version",
        choices=("legacy", "v2", "v3"),
        default=None,
        help=(
            "Reward version used when building the evaluation environment. "
            "Defaults to --config-json or legacy."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for evaluation outputs (default: evaluation/results).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help=(
            "Request on-screen rendering.  The current DriveMindEnv is "
            "headless-only (use_render must be False), so this fails clearly."
        ),
    )

    args = parser.parse_args(argv)

    # Restore the effective training config snapshot (if supplied) before
    # validating defaults.  Explicit CLI flags still take precedence.
    base_config = (
        TrainingConfig.load_json(args.config_json)
        if args.config_json is not None
        else TrainingConfig()
    )
    if args.horizon is None:
        args.horizon = int(base_config.horizon)
    if args.observation_version is None:
        args.observation_version = base_config.observation_version
    if args.reward_version is None:
        args.reward_version = base_config.reward_version
    if args.train_start_seed is None:
        args.train_start_seed = int(base_config.start_seed)
    if args.train_num_scenarios is None:
        args.train_num_scenarios = int(base_config.num_scenarios)
    if args.config_json is not None and args.speed_governor_mps is None:
        args.speed_governor_mps = base_config.eval_speed_governor_mps
    args.base_config = base_config

    if args.observation_version not in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"):
        parser.error(
            f"unsupported observation version {args.observation_version!r}"
        )
    if args.reward_version not in ("legacy", "v2", "v3"):
        parser.error(f"unsupported reward version {args.reward_version!r}")
    if args.observation_version == "v4" and args.steering_assist_weight > 0.0:
        parser.error(
            "--steering-assist-weight is not supported for observation v4 "
            "(the 275-d vector has no navigation observation key)."
        )
    if args.observation_version in ("v5", "v6", "v7", "v8") and args.steering_assist_weight > 0.0:
        parser.error(
            f"--steering-assist-weight is not supported for observation "
            f"{args.observation_version} (waypoints have shape (15, 3) and "
            f"use the {args.observation_version} contract)."
        )

    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if args.start_seed < 0:
        parser.error("--start-seed must be >= 0")
    if args.train_start_seed < 0:
        parser.error("--train-start-seed must be >= 0")
    if args.train_num_scenarios < 1:
        parser.error("--train-num-scenarios must be >= 1")
    if args.max_steps < 0:
        parser.error("--max-steps must be >= 0")
    if args.speed_governor_mps is not None and args.speed_governor_mps <= 0:
        parser.error("--speed-governor-mps must be > 0")
    if not 0.0 <= args.steering_assist_weight <= 1.0:
        parser.error("--steering-assist-weight must be in [0, 1]")
    if args.steering_assist_gain <= 0:
        parser.error("--steering-assist-gain must be > 0")
    if args.aeb_distance_m is not None and args.aeb_distance_m <= 0:
        parser.error("--aeb-distance-m must be > 0")
    if args.aeb_ttc_s < 0:
        parser.error("--aeb-ttc-s must be >= 0")
    if not -1.0 <= args.aeb_brake_throttle <= 1.0:
        parser.error("--aeb-brake-throttle must be in [-1, 1]")
    if args.aeb_num_lasers < 8:
        parser.error("--aeb-num-lasers must be >= 8")
    if not 0 < args.aeb_half_angle_deg < 180:
        parser.error("--aeb-half-angle-deg must be in (0, 180)")
    if args.horizon < 1:
        parser.error("--horizon must be >= 1")
    if args.render:
        parser.error(
            "--render is not supported by the current DriveMindEnv: "
            "use_render is a validated invariant and must be False."
        )

    return args


def apply_speed_governor(
    action: Any,
    *,
    speed_mps: float,
    cap_mps: float,
) -> np.ndarray:
    """Clip throttle and brake when the ego exceeds ``cap_mps``.

    Steering is passed through unchanged.  The governor is an optional
    inference-time safety layer; it never modifies the trained weights.
    """

    governed = np.asarray(action, dtype=np.float32).reshape(-1).copy()
    if governed.shape != (2,):
        raise ValueError(
            f"speed governor expected a (2,) action, got {governed.shape}"
        )
    if speed_mps > cap_mps:
        brake_throttle = float(
            np.clip((cap_mps - speed_mps) / 3.0, -1.0, 1.0)
        )
        governed[1] = min(float(governed[1]), brake_throttle)
    return governed


def waypoint_steering(
    navigation: Any,
    *,
    scale_m: float = 100.0,
    gain: float = 2.0,
    min_forward_m: float = 5.0,
) -> float:
    """Return a steering command toward the first useful route waypoint.

    The v2 navigation observation is ``(3, 3)`` in the ego frame, encoded as
    ``[forward / scale_m, lateral / scale_m, valid]``.  The first waypoint whose
    endpoint is not extremely close is used as the aim point.
    """

    waypoints = np.asarray(navigation, dtype=np.float64)
    if waypoints.ndim != 2 or waypoints.shape[1] < 3:
        return 0.0
    for forward, lateral, valid in waypoints:
        if not np.isfinite([forward, lateral, valid]).all() or valid < 0.5:
            continue
        forward_m = float(forward) * scale_m
        lateral_m = float(lateral) * scale_m
        if forward_m < min_forward_m:
            continue
        angle = float(np.arctan2(lateral_m, forward_m))
        return float(np.clip(gain * angle, -1.0, 1.0))
    return 0.0


def front_lidar_distance_m(
    raw_env: Any,
    *,
    num_lasers: int,
    half_angle_deg: float,
    perceive_distance_m: float,
) -> float:
    """Return the closest front-facing lidar hit in metres, or ``inf``.

    Failures are raised instead of being converted to ``inf``.  The old
    implementation passed the ``PhysicsWorld`` wrapper to ``Lidar.perceive``
    and swallowed the resulting ``AttributeError``, so AEB silently never
    braked.  If AEB is requested, a broken sensor must be visible.
    """

    vehicle = getattr(getattr(raw_env, "_env", None), "agent", None)
    if vehicle is None:
        raise RuntimeError("AEB requires a reset MetaDrive environment.")
    lidar = getattr(vehicle, "lidar", None)
    if lidar is None:
        raise RuntimeError("AEB requires MetaDrive's lidar sensor.")
    physics_world = raw_env._physics_world()
    if physics_world is None:
        raise RuntimeError("AEB could not read MetaDrive's physics world.")

    cloud, _ = lidar.perceive(
        vehicle,
        physics_world,
        num_lasers=num_lasers,
        distance=perceive_distance_m,
    )
    points = np.asarray(cloud, dtype=np.float64).reshape(-1)
    if points.size == 0:
        return float("inf")
    half = min(
        points.size // 2,
        max(1, int(round(points.size * half_angle_deg / 360.0))),
    )
    front = np.concatenate([points[: half + 1], points[-half:]])
    return float(front.min()) * perceive_distance_m


def apply_aeb(
    action: Any,
    *,
    front_distance_m: float,
    speed_mps: float,
    distance_m: float,
    ttc_s: float,
    brake_throttle: float,
) -> np.ndarray:
    """Override throttle with braking when a front obstacle is too close."""

    braked = np.asarray(action, dtype=np.float32).reshape(-1).copy()
    if braked.shape != (2,):
        raise ValueError(f"AEB expected a (2,) action, got {braked.shape}")
    ttc = front_distance_m / max(abs(speed_mps), 1e-3)
    if front_distance_m < distance_m or (ttc_s > 0.0 and ttc < ttc_s):
        braked[1] = min(float(braked[1]), float(brake_throttle))
    return braked


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    return torch.device(requested)


def seed_range(start: int, count: int) -> tuple[int, int]:
    """Inclusive seed range [start, start + count - 1]."""
    return start, start + count - 1


def ranges_overlap(
    a: tuple[int, int],
    b: tuple[int, int],
) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def observation_speed_mps(raw_env: DriveMindEnv, obs: Any) -> float:
    """Return ego speed in m/s for either Dict telemetry or v4 observations."""
    if isinstance(obs, Mapping) and "telemetry" in obs:
        return float(obs["telemetry"][0])
    vehicle = raw_env._get_vehicle()
    return float(vehicle.speed)


def describe_space(space: spaces.Space) -> str:
    if isinstance(space, spaces.Dict):
        return ", ".join(
            f"{key}: {describe_space(subspace)}"
            for key, subspace in sorted(space.spaces.items())
        )
    return f"{space.shape} {space.dtype}"


def check_space_compatibility(
    model_space: spaces.Space,
    env_space: spaces.Space,
    name: str,
) -> None:
    """Reject a checkpoint whose expected observation/action space differs."""
    if isinstance(model_space, spaces.Dict):
        if not isinstance(env_space, spaces.Dict):
            raise ValueError(
                f"{name} mismatch: model expects a Dict, env provides "
                f"{type(env_space).__name__}."
            )
        if set(model_space.spaces) != set(env_space.spaces):
            raise ValueError(
                f"{name} keys mismatch: model={sorted(model_space.spaces)}, "
                f"env={sorted(env_space.spaces)}."
            )
        for key in model_space.spaces:
            check_space_compatibility(
                model_space.spaces[key],
                env_space.spaces[key],
                f"{name}[{key}]",
            )
        return

    if model_space.shape != env_space.shape:
        raise ValueError(
            f"{name} shape mismatch: model={model_space.shape}, "
            f"env={env_space.shape}."
        )
    if model_space.dtype != env_space.dtype:
        raise ValueError(
            f"{name} dtype mismatch: model={model_space.dtype}, "
            f"env={env_space.dtype}."
        )


def validate_observation(env: DriveMindEnv, obs: Mapping[str, Any]) -> None:
    """Check the evaluation observation against the agreed contract."""
    if isinstance(env.observation_space, spaces.Box):
        if not isinstance(obs, np.ndarray):
            raise TypeError(
                f"Observation must be a NumPy array for v4, got {type(obs).__name__}."
            )
        if obs.shape != (EXPERT_OBSERVATION_DIM,):
            raise ValueError(
                f"Unexpected v4 observation shape: {obs.shape}; "
                f"expected ({EXPERT_OBSERVATION_DIM},)."
            )
        if obs.dtype != np.float32:
            raise ValueError(f"Unexpected v4 observation dtype: {obs.dtype}.")
        if not np.all(np.isfinite(obs)):
            raise ValueError("v4 observation contains non-finite values.")
        if float(obs.min()) < 0.0 or float(obs.max()) > 1.0:
            raise ValueError("v4 observation values are outside [0, 1].")
        if not env.observation_space.contains(obs):
            raise ValueError(
                "Observation is not contained in the environment observation space."
            )
        return

    if "waypoints" in env.observation_space.spaces:
        is_v6 = "navigation_planner" in env.observation_space.spaces
        is_v7 = "lidar" in env.observation_space.spaces
        is_v8 = "lead_vehicle" in env.observation_space.spaces
        label = "v8" if is_v8 else ("v7" if is_v7 else ("v6" if is_v6 else "v5"))
        expected_keys = ("image", "telemetry", "waypoints", "gps_imu", "traffic_light")
        if is_v6:
            expected_keys = expected_keys + ("navigation_planner",)
        if is_v7:
            expected_keys = expected_keys + ("lidar", "obstacle_features")
        if is_v8:
            expected_keys = expected_keys + ("lead_vehicle",)
        for key in expected_keys:
            if key not in obs or not isinstance(obs[key], np.ndarray):
                raise TypeError(
                    f"Observation {label} key '{key}' must be a NumPy array."
                )
        image = obs["image"]
        if tuple(image.shape) != (84, 84, 3, 1):
            raise ValueError(f"Unexpected v5 image shape: {image.shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"Unexpected image dtype: {image.dtype}")
        if int(image.min()) < 0 or int(image.max()) > 255:
            raise ValueError("Image values are outside [0, 255].")
        if tuple(obs["telemetry"].shape) != (4,) or obs["telemetry"].dtype != np.float32:
            raise ValueError("Unexpected v5 telemetry vector.")
        if tuple(obs["waypoints"].shape) != V5_WAYPOINT_SHAPE:
            raise ValueError(f"Unexpected v5 waypoints shape: {obs['waypoints'].shape}")
        if tuple(obs["gps_imu"].shape) != (V5_GPS_IMU_DIM,):
            raise ValueError(f"Unexpected v5 gps_imu shape: {obs['gps_imu'].shape}")
        if tuple(obs["traffic_light"].shape) != (V5_TRAFFIC_LIGHT_DIM,):
            raise ValueError(
                f"Unexpected v5 traffic_light shape: {obs['traffic_light'].shape}"
            )
        vector_keys = ["telemetry", "waypoints", "gps_imu", "traffic_light"]
        if is_v6:
            if tuple(obs["navigation_planner"].shape) != (NAV_PLANNER_DIM,):
                raise ValueError(
                    "Unexpected v6 navigation_planner shape: "
                    f"{obs['navigation_planner'].shape}"
                )
            vector_keys.append("navigation_planner")
        if is_v7:
            if tuple(obs["lidar"].shape) != PPO_LIDAR_SHAPE:
                raise ValueError(
                    f"Unexpected v7 lidar shape: {obs['lidar'].shape}"
                )
            if tuple(obs["obstacle_features"].shape) != (OBSTACLE_FEATURE_DIM,):
                raise ValueError(
                    "Unexpected v7 obstacle_features shape: "
                    f"{obs['obstacle_features'].shape}"
                )
            if obs["lidar"].dtype != np.float32:
                raise ValueError(
                    f"Unexpected v7 lidar dtype: {obs['lidar'].dtype}"
                )
            if not np.all(np.isfinite(obs["lidar"])):
                raise ValueError("v7 lidar contains non-finite values.")
            if float(obs["lidar"].min()) < 0.0 or float(obs["lidar"].max()) > 1.0:
                raise ValueError("v7 lidar values are outside [0, 1].")
            vector_keys.extend(["obstacle_features"])
        if is_v8:
            if tuple(obs["lead_vehicle"].shape) != (LEAD_VEHICLE_DIM,):
                raise ValueError(
                    "Unexpected v8 lead_vehicle shape: "
                    f"{obs['lead_vehicle'].shape}"
                )
            vector_keys.append("lead_vehicle")
        for key in vector_keys:
            if obs[key].dtype != np.float32:
                raise ValueError(f"Unexpected {label} {key} dtype: {obs[key].dtype}")
            if not np.all(np.isfinite(obs[key])):
                raise ValueError(f"{label} {key} contains non-finite values.")
        if not env.observation_space.contains(obs):
            raise ValueError(
                "Observation is not contained in the environment observation space."
            )
        return

    if not isinstance(obs, Mapping):
        raise TypeError(f"Observation must be a mapping, got {type(obs).__name__}.")

    image = obs.get("image")
    telemetry = obs.get("telemetry")

    if not isinstance(image, np.ndarray):
        raise TypeError("Observation 'image' must be a NumPy array.")
    if image.shape != PPO_IMAGE_SHAPE:
        raise ValueError(
            f"Unexpected image shape: {image.shape}. "
            f"The PPO pipeline is locked to {PPO_IMAGE_SHAPE}."
        )
    if image.dtype != np.uint8:
        raise ValueError(f"Unexpected image dtype: {image.dtype}.")
    if int(image.min()) < 0 or int(image.max()) > 255:
        raise ValueError("Image values are outside [0, 255].")

    telemetry_space = env.observation_space.spaces.get("telemetry")
    if telemetry_space is None:
        raise ValueError("Environment has no telemetry observation space.")
    if not isinstance(telemetry, np.ndarray):
        raise TypeError("Observation 'telemetry' must be a NumPy array.")
    if telemetry.shape != tuple(telemetry_space.shape):
        raise ValueError(
            f"Unexpected telemetry shape: {telemetry.shape}; "
            f"expected {tuple(telemetry_space.shape)}."
        )
    if telemetry.dtype != np.float32:
        raise ValueError(f"Unexpected telemetry dtype: {telemetry.dtype}.")
    if not np.all(np.isfinite(telemetry)):
        raise ValueError(f"Telemetry contains non-finite values: {telemetry}.")

    if "navigation" in env.observation_space.spaces:
        navigation = obs.get("navigation")
        if not isinstance(navigation, np.ndarray):
            raise TypeError("Observation 'navigation' must be a NumPy array.")
        if navigation.shape != PPO_NAVIGATION_SHAPE:
            raise ValueError(
                f"Unexpected navigation shape: {navigation.shape}; "
                f"expected {PPO_NAVIGATION_SHAPE}."
            )
        if navigation.dtype != np.float32:
            raise ValueError(
                f"Unexpected navigation dtype: {navigation.dtype}."
            )
        if not np.all(np.isfinite(navigation)):
            raise ValueError("Navigation contains non-finite values.")

    if "lidar" in env.observation_space.spaces:
        lidar = obs.get("lidar")
        if not isinstance(lidar, np.ndarray):
            raise TypeError("Observation 'lidar' must be a NumPy array.")
        if lidar.shape != PPO_LIDAR_SHAPE:
            raise ValueError(
                f"Unexpected lidar shape: {lidar.shape}; "
                f"expected {PPO_LIDAR_SHAPE}."
            )
        if lidar.dtype != np.float32:
            raise ValueError(f"Unexpected lidar dtype: {lidar.dtype}.")
        if not np.all(np.isfinite(lidar)):
            raise ValueError("Lidar contains non-finite values.")
        if float(lidar.min()) < 0.0 or float(lidar.max()) > 1.0:
            raise ValueError("Lidar values are outside [0, 1].")

    if not env.observation_space.contains(obs):
        raise ValueError("Observation is not contained in the environment observation space.")


def as_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    try:
        return bool(value)
    except (TypeError, ValueError):
        return None


def as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def merge_bool(current: Optional[bool], value: Any) -> Optional[bool]:
    """OR-merge an optional boolean event flag across steps."""
    value = as_bool(value)
    if value is None:
        return current
    if current is None:
        return value
    return current or value


def collision_from_info(info: Mapping[str, Any]) -> Optional[bool]:
    """Prefer MetaDrive's aggregate 'crash' key, then fall back to specifics."""
    crash = as_bool(info.get("crash"))
    if crash is not None:
        return crash

    parts = [
        as_bool(info.get(key))
        for key in (
            "crash_vehicle",
            "crash_object",
            "crash_human",
            "crash_building",
            "crash_sidewalk",
        )
    ]
    parts = [part for part in parts if part is not None]
    return any(parts) if parts else None


def termination_reason(
    *,
    success: Optional[bool],
    out_of_road: Optional[bool],
    collision: Optional[bool],
    terminated: bool,
    truncated: bool,
    max_step: Optional[bool],
    hit_step_limit: bool,
) -> str:
    if success:
        return "success"
    if out_of_road:
        return "out_of_road"
    if collision:
        return "collision"
    if hit_step_limit:
        return "evaluation_step_limit"
    if truncated and max_step:
        return "max_step"
    if truncated:
        return "truncated"
    if terminated:
        return "terminated_other"
    return "unknown"


def mean_std(values: list[Optional[float]]) -> dict[str, Any]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {
        "mean": statistics.fmean(clean),
        "std": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
        "n": len(clean),
    }


def rate(
    rows: list[dict[str, Any]],
    key: str,
) -> tuple[Optional[float], int]:
    values = [row[key] for row in rows if row[key] is not None]
    if not values:
        return None, 0
    return sum(1 for value in values if value) / len(values), len(values)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "episode",
        "scenario_index",
        "metadrive_seed",
        "episode_reward",
        "episode_length",
        "mean_speed_mps",
        "max_speed_mps",
        "success",
        "collision",
        "out_of_road",
        "termination_reason",
        "route_completion",
        "terminated",
        "truncated",
        "hit_step_limit",
        "wall_time_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: "" if row.get(key) is None else row.get(key)
                    for key in fieldnames
                }
            )


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_report(path: Path, summary: Mapping[str, Any]) -> None:
    metadata = summary["metadata"]
    metrics = summary["metrics"]

    lines = [
        "DriveMind PPO Evaluation Report",
        "=" * 31,
        "",
        f"Generated: {metadata['generated_at']}",
        f"Model: {metadata['model_path']}",
        f"VecNormalize: {metadata['vecnormalize_path']}",
        f"Model timesteps: {metadata['model_timesteps']}",
        f"Device: {metadata['device']}",
        f"Deterministic: {metadata['deterministic']}",
        f"Episodes completed: {metadata['episodes_completed']}",
        f"Training seed range: {metadata['training_seed_range']}",
        f"Evaluation seed range: {metadata['evaluation_seed_range']}",
        f"Seed ranges overlap: {metadata['seed_ranges_overlap']}",
        f"Scenario mapping: {metadata['scenario_mapping']}",
        (
            "VecNormalize observation stats unchanged: "
            f"{metadata['vecnormalize'].get('obs_rms_counts_unchanged')}"
        ),
        f"Environment observations: {metadata['observation_contract']}",
        f"Environment actions: {metadata['action_contract']}",
        "",
        "Aggregate metrics",
        "-" * 17,
        (
            f"Episode reward: mean={metrics['episode_reward']['mean']}, "
            f"std={metrics['episode_reward']['std']}, "
            f"min={metrics['episode_reward']['min']}, "
            f"max={metrics['episode_reward']['max']}"
        ),
        (
            f"Episode length: mean={metrics['episode_length']['mean']}, "
            f"std={metrics['episode_length']['std']}, "
            f"min={metrics['episode_length']['min']}, "
            f"max={metrics['episode_length']['max']}"
        ),
        (
            f"Mean speed (m/s): mean={metrics['mean_speed_mps']['mean']}, "
            f"std={metrics['mean_speed_mps']['std']}"
        ),
        (
            f"Max speed (m/s): mean={metrics['max_speed_mps']['mean']}, "
            f"std={metrics['max_speed_mps']['std']}"
        ),
        f"Success rate: {metrics['success_rate']}",
        f"Collision rate: {metrics['collision_rate']}",
        f"Out-of-road rate: {metrics['out_of_road_rate']}",
        f"Route completion: mean={metrics['route_completion']['mean']}",
        f"Valid episodes: {metrics['valid_episodes']}",
        f"Episodes with unavailable metrics: {metrics['episodes_with_unavailable_metrics']}",
        f"Unavailable metrics: {metrics['unavailable_metrics']}",
        f"Termination reasons: {metrics['termination_reason_counts']}",
        "",
        "Caveats",
        "-" * 7,
        "- These results describe only the evaluated episodes and seeds.",
        "- A successful evaluation run does not imply that the agent drives well.",
        "- Unavailable metrics are reported as null/empty rather than guessed.",
    ]

    for name in ("success", "collision", "out_of_road"):
        available = metrics[f"{name}_available_episodes"]
        if available < metadata["episodes_completed"]:
            lines.append(
                f"- The {name} signal was available for {available}/"
                f"{metadata['episodes_completed']} episodes; its rate uses "
                "available episodes only."
            )

    if metadata["max_steps"]:
        lines.append(
            f"- A per-episode step cap of {metadata['max_steps']} was applied; "
            "episodes are partial and metrics are not directly comparable to "
            "full-horizon episodes."
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    training_range = seed_range(args.train_start_seed, args.train_num_scenarios)
    evaluation_range = seed_range(args.start_seed, args.episodes)

    if ranges_overlap(training_range, evaluation_range):
        raise ValueError(
            "Evaluation seed range overlaps the training seed range: "
            f"training={training_range}, evaluation={evaluation_range}. "
            "Choose --start-seed outside the training range."
        )

    device = resolve_device(args.device)

    # Deterministic prediction should also be numerically reproducible where
    # the CUDA kernels allow it (the CNN is the only source of GPU reductions).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep the evaluation environment identical to training: restore the
    # effective training config snapshot (reward coefficients, lidar/waypoint
    # settings, speed governor, horizon, observation version) and only change
    # the seed range and worker count for evaluation.
    base_config = getattr(args, "base_config", TrainingConfig())
    config = replace(
        base_config,
        num_envs=1,
        start_seed=args.start_seed,
        num_scenarios=args.episodes,
        horizon=args.horizon,
        observation_version=args.observation_version,
        reward_version=args.reward_version,
        map_region_size=base_config.eval_map_region_size,
    )

    venv: Optional[DummyVecEnv] = None
    vec_normalize: Optional[VecNormalize] = None
    vecnormalize_metadata: dict[str, Any] = {}
    obs_rms_counts_before: dict[str, float] = {}
    rows: list[dict[str, Any]] = []

    try:
        # One MetaDrive instance only.  The environment factory is the same one
        # used during training.
        venv = DummyVecEnv([make_env(config)])
        raw_env = venv.envs[0]

        if not isinstance(raw_env, DriveMindEnv):
            raise TypeError(
                f"Expected the factory to create DriveMindEnv, got "
                f"{type(raw_env).__name__}."
            )

        env_config = raw_env.config
        if env_config["norm_pixel"] is not False:
            raise ValueError("Evaluation requires norm_pixel=False.")
        if env_config["image_on_cuda"] is not False:
            raise ValueError("Evaluation requires image_on_cuda=False.")
        if env_config["start_seed"] != args.start_seed:
            raise ValueError(
                f"Environment start_seed is {env_config['start_seed']}, "
                f"expected {args.start_seed}."
            )
        if env_config["num_scenarios"] != args.episodes:
            raise ValueError(
                f"Environment num_scenarios is {env_config['num_scenarios']}, "
                f"expected {args.episodes}."
            )

        vec_normalize = VecNormalize.load(str(args.vecnormalize), venv)
        vec_normalize.training = False
        vec_normalize.norm_reward = False

        vecnormalize_metadata = {
            "training": bool(vec_normalize.training),
            "norm_obs": bool(vec_normalize.norm_obs),
            "norm_reward": bool(vec_normalize.norm_reward),
            "norm_obs_keys": (
                list(vec_normalize.norm_obs_keys)
                if vec_normalize.norm_obs_keys is not None
                else None
            ),
        }

        if vec_normalize.norm_obs:
            if args.observation_version == "v4":
                if isinstance(vec_normalize.obs_rms, dict):
                    raise ValueError(
                        "v4 VecNormalize statistics must be a single Box "
                        "RunningMeanStd, got a dict."
                    )
                if vec_normalize.norm_obs_keys is not None:
                    raise ValueError(
                        "v4 VecNormalize norm_obs_keys must be None, got "
                        f"{vec_normalize.norm_obs_keys!r}."
                    )
                obs_rms_counts_before = {
                    "box": float(vec_normalize.obs_rms.count)
                }
            else:
                if not isinstance(vec_normalize.obs_rms, dict):
                    raise ValueError(
                        "Saved VecNormalize does not contain per-key observation statistics."
                    )
                expected_rms_keys = (
                    (
                        {"telemetry", "waypoints", "gps_imu", "traffic_light"}
                        | (
                            {"navigation_planner"}
                            if args.observation_version in ("v6", "v7", "v8")
                            else set()
                        )
                        | (
                            {"obstacle_features"}
                            if args.observation_version in ("v7", "v8")
                            else set()
                        )
                        | (
                            {"lead_vehicle"}
                            if args.observation_version == "v8"
                            else set()
                        )
                    )
                    if args.observation_version in ("v5", "v6", "v7", "v8")
                    else {"telemetry"}
                )
                if set(vec_normalize.obs_rms) != expected_rms_keys:
                    raise ValueError(
                        "Saved VecNormalize statistics are incompatible: expected "
                        f"{sorted(expected_rms_keys)}, got {sorted(vec_normalize.obs_rms)}."
                    )
                if set(vec_normalize.norm_obs_keys or []) != expected_rms_keys:
                    raise ValueError(
                        "Saved VecNormalize norm_obs_keys are incompatible: expected "
                        f"{sorted(expected_rms_keys)}, got {vec_normalize.norm_obs_keys}."
                    )
                obs_rms_counts_before = {
                    key: float(rms.count)
                    for key, rms in vec_normalize.obs_rms.items()
                }

        model = PPO.load(str(args.model), device=device)
        model.policy.set_training_mode(False)

        check_space_compatibility(
            model.observation_space,
            raw_env.observation_space,
            "observation space",
        )
        check_space_compatibility(
            model.action_space,
            raw_env.action_space,
            "action space",
        )

        print("DriveMind PPO evaluation")
        print(f"  model: {args.model}")
        print(f"  VecNormalize: {args.vecnormalize}")
        print(f"  device: {device}")
        print(f"  deterministic: {not args.stochastic}")
        print(f"  training seed range: {training_range}")
        print(f"  evaluation seed range: {evaluation_range}")
        print(f"  episodes: {args.episodes}")
        print(f"  output: {output_dir.resolve()}")

        for episode in range(args.episodes):
            scenario_index = episode
            expected_seed = args.start_seed + scenario_index
            started_at = time.perf_counter()

            obs, info = raw_env.reset(
                seed=expected_seed,
                options={"scenario_index": scenario_index},
            )
            validate_observation(raw_env, obs)

            actual_seed = info.get("drivemind_metadrive_seed")
            if actual_seed != expected_seed:
                raise RuntimeError(
                    "Scenario seed mapping mismatch: "
                    f"expected {expected_seed}, got {actual_seed}."
                )
            if info.get("env_seed") != expected_seed:
                raise RuntimeError(
                    "MetaDrive env_seed mismatch: "
                    f"expected {expected_seed}, got {info.get('env_seed')}."
                )
            if info.get("drivemind_scenario_index") != scenario_index:
                raise RuntimeError(
                    "Scenario index mismatch: "
                    f"expected {scenario_index}, "
                    f"got {info.get('drivemind_scenario_index')}."
                )

            speeds = [observation_speed_mps(raw_env, obs)]
            episode_reward = 0.0
            steps = 0
            terminated = False
            truncated = False
            hit_step_limit = False
            last_info: Mapping[str, Any] = info

            any_success = as_bool(info.get("arrive_dest"))
            any_collision = collision_from_info(info)
            any_out_of_road = as_bool(info.get("out_of_road"))

            while True:
                if args.max_steps and steps >= args.max_steps:
                    hit_step_limit = True
                    break

                normalized_obs = vec_normalize.normalize_obs(obs)
                action, _ = model.predict(
                    normalized_obs,
                    deterministic=not args.stochastic,
                )
                action = np.asarray(action, dtype=np.float32).reshape(-1)
                if action.shape != (2,):
                    raise RuntimeError(
                        f"Model returned action shape {action.shape}, expected (2,)."
                    )
                action = np.clip(action, -1.0, 1.0)

                if args.steering_assist_weight > 0.0:
                    assist = waypoint_steering(
                        obs["navigation"],
                        gain=float(args.steering_assist_gain),
                    )
                    weight = float(args.steering_assist_weight)
                    action[0] = (1.0 - weight) * float(action[0]) + weight * assist

                if args.speed_governor_mps is not None:
                    action = apply_speed_governor(
                        action,
                        speed_mps=observation_speed_mps(raw_env, obs),
                        cap_mps=float(args.speed_governor_mps),
                    )

                if args.aeb_distance_m is not None:
                    front_distance = front_lidar_distance_m(
                        raw_env,
                        num_lasers=int(args.aeb_num_lasers),
                        half_angle_deg=float(args.aeb_half_angle_deg),
                        perceive_distance_m=max(
                            20.0, float(args.aeb_distance_m) * 3.0
                        ),
                    )
                    action = apply_aeb(
                        action,
                        front_distance_m=front_distance,
                        speed_mps=observation_speed_mps(raw_env, obs),
                        distance_m=float(args.aeb_distance_m),
                        ttc_s=float(args.aeb_ttc_s),
                        brake_throttle=float(args.aeb_brake_throttle),
                    )

                obs, reward, terminated, truncated, info = raw_env.step(action)
                validate_observation(raw_env, obs)

                steps += 1
                episode_reward += float(reward)
                speeds.append(observation_speed_mps(raw_env, obs))
                last_info = info

                any_success = merge_bool(any_success, info.get("arrive_dest"))
                any_collision = merge_bool(any_collision, collision_from_info(info))
                any_out_of_road = merge_bool(any_out_of_road, info.get("out_of_road"))

                if terminated or truncated:
                    break

            final_success = as_bool(last_info.get("arrive_dest"))
            final_collision = collision_from_info(last_info)
            final_out_of_road = as_bool(last_info.get("out_of_road"))
            final_max_step = as_bool(last_info.get("max_step"))
            route_completion = as_float(last_info.get("route_completion"))

            reason = termination_reason(
                success=final_success,
                out_of_road=final_out_of_road,
                collision=final_collision,
                terminated=terminated,
                truncated=truncated,
                max_step=final_max_step,
                hit_step_limit=hit_step_limit,
            )

            wall_time = time.perf_counter() - started_at
            row = {
                "episode": episode + 1,
                "scenario_index": scenario_index,
                "metadrive_seed": expected_seed,
                "episode_reward": episode_reward,
                "episode_length": steps,
                "mean_speed_mps": statistics.fmean(speeds) if speeds else None,
                "max_speed_mps": max(speeds) if speeds else None,
                "success": any_success,
                "collision": any_collision,
                "out_of_road": any_out_of_road,
                "termination_reason": reason,
                "route_completion": route_completion,
                "terminated": terminated,
                "truncated": truncated,
                "hit_step_limit": hit_step_limit,
                "wall_time_s": wall_time,
            }
            rows.append(row)

            print(
                f"[{episode + 1}/{args.episodes}] "
                f"scenario={scenario_index} seed={expected_seed} "
                f"reward={episode_reward:.4f} steps={steps} "
                f"reason={reason} "
                f"success={any_success} collision={any_collision} "
                f"out_of_road={any_out_of_road}"
            )

        if vec_normalize.norm_obs:
            if args.observation_version == "v4":
                obs_rms_counts_after = {
                    "box": float(vec_normalize.obs_rms.count)
                }
            else:
                obs_rms_counts_after = {
                    key: float(rms.count)
                    for key, rms in vec_normalize.obs_rms.items()
                }
            if obs_rms_counts_after != obs_rms_counts_before:
                raise RuntimeError(
                    "VecNormalize observation statistics changed during "
                    f"evaluation: before={obs_rms_counts_before}, "
                    f"after={obs_rms_counts_after}."
                )
            vecnormalize_metadata["obs_rms_counts"] = obs_rms_counts_after
            vecnormalize_metadata["obs_rms_counts_unchanged"] = True
        else:
            vecnormalize_metadata["obs_rms_counts_unchanged"] = None

    finally:
        if vec_normalize is not None:
            vec_normalize.close()
        elif venv is not None:
            venv.close()

    summary = build_summary(
        args=args,
        rows=rows,
        training_range=training_range,
        evaluation_range=evaluation_range,
        device=device,
        model_timesteps=int(model.num_timesteps),
        vecnormalize_metadata=vecnormalize_metadata,
    )

    write_csv(output_dir / "evaluation_results.csv", rows)
    write_json(output_dir / "evaluation_summary.json", summary)
    write_report(output_dir / "evaluation_report.txt", summary)

    print("")
    print("Evaluation complete.")
    print(f"  CSV: {output_dir / 'evaluation_results.csv'}")
    print(f"  JSON: {output_dir / 'evaluation_summary.json'}")
    print(f"  report: {output_dir / 'evaluation_report.txt'}")

    return summary


def build_summary(
    *,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    training_range: tuple[int, int],
    evaluation_range: tuple[int, int],
    device: torch.device,
    model_timesteps: int,
    vecnormalize_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    success_rate, success_n = rate(rows, "success")
    collision_rate, collision_n = rate(rows, "collision")
    out_of_road_rate, out_of_road_n = rate(rows, "out_of_road")

    unavailable_metrics = [
        key
        for key in TERMINATION_METRIC_KEYS
        if all(row.get(key) is None for row in rows)
    ]
    if all(
        row.get("termination_reason") in (None, "unknown")
        for row in rows
    ):
        unavailable_metrics.append("termination_reason")

    episodes_with_unavailable_metrics = sum(
        1
        for row in rows
        if any(row.get(key) is None for key in TERMINATION_METRIC_KEYS)
        or row.get("termination_reason") in (None, "unknown")
    )

    termination_reason_counts = Counter(
        row["termination_reason"] for row in rows
    )

    summary = {
        "metadata": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_path": str(args.model.resolve()),
            "vecnormalize_path": str(args.vecnormalize.resolve()),
            "model_timesteps": model_timesteps,
            "device": str(device),
            "deterministic": not args.stochastic,
            "seed": args.seed,
            "episodes_requested": args.episodes,
            "episodes_completed": len(rows),
            "training_seed_range": list(training_range),
            "evaluation_seed_range": list(evaluation_range),
            "seed_ranges_overlap": ranges_overlap(training_range, evaluation_range),
            "scenario_mapping": "metadrive_seed = start_seed + scenario_index",
            "max_steps": args.max_steps,
            "speed_governor_mps": args.speed_governor_mps,
            "steering_assist_weight": args.steering_assist_weight,
            "steering_assist_gain": args.steering_assist_gain,
            "aeb": {
                "distance_m": args.aeb_distance_m,
                "ttc_s": args.aeb_ttc_s,
                "brake_throttle": args.aeb_brake_throttle,
                "num_lasers": args.aeb_num_lasers,
                "half_angle_deg": args.aeb_half_angle_deg,
            },
            "horizon": args.horizon,
            "observation_version": args.observation_version,
            "reward_version": args.reward_version,
            "observation_contract": (
                {
                    "image": "(84, 84, 3, 1) uint8 [0, 255]",
                    "telemetry": f"({PPO_TELEMETRY_DIM_V2},) float32",
                    "waypoints": f"{V5_WAYPOINT_SHAPE} float32",
                    "gps_imu": f"({V5_GPS_IMU_DIM},) float32",
                    "traffic_light": f"({V5_TRAFFIC_LIGHT_DIM},) float32",
                    **(
                        {
                            "navigation_planner": f"({NAV_PLANNER_DIM},) float32",
                            "navigation_planner_features": list(
                                NAV_PLANNER_FEATURE_NAMES
                            ),
                        }
                        if args.observation_version in ("v6", "v7", "v8")
                        else {}
                    ),
                    **(
                        {
                            "lidar": f"{PPO_LIDAR_SHAPE} float32 [0, 1]",
                            "obstacle_features": (
                                f"({OBSTACLE_FEATURE_DIM},) float32"
                            ),
                            "obstacle_feature_names": list(
                                OBSTACLE_FEATURE_NAMES
                            ),
                        }
                        if args.observation_version in ("v7", "v8")
                        else {}
                    ),
                    **(
                        {
                            "lead_vehicle": f"({LEAD_VEHICLE_DIM},) float32",
                            "lead_vehicle_features": list(
                                LEAD_VEHICLE_FEATURE_NAMES
                            ),
                        }
                        if args.observation_version == "v8"
                        else {}
                    ),
                }
                if args.observation_version in ("v5", "v6", "v7", "v8")
                else {
                    "observation": (
                        f"metadrive_lidar_state ({EXPERT_OBSERVATION_DIM},) "
                        "float32 [0, 1] (obs_correction applied)"
                    )
                }
                if args.observation_version == "v4"
                else {
                    "image": f"{PPO_IMAGE_SHAPE} uint8 [0, 255]",
                    "telemetry": (
                        f"({PPO_TELEMETRY_DIM_V2},) float32"
                        if args.observation_version in ("v2", "v3")
                        else f"({PPO_TELEMETRY_DIM},) float32"
                    ),
                    **(
                        {"navigation": f"{PPO_NAVIGATION_SHAPE} float32"}
                        if args.observation_version in ("v2", "v3")
                        else {}
                    ),
                    **(
                        {"lidar": f"{PPO_LIDAR_SHAPE} float32 [0, 1]"}
                        if args.observation_version == "v3"
                        else {}
                    ),
                }
            ),
            "action_contract": "(2,) float32 in [-1, 1]",
            "evaluation_config": {
                "reward_target_speed_kmh": getattr(
                    args.base_config, "reward_target_speed_kmh", None
                ),
                "reward_min_speed_kmh": getattr(
                    args.base_config, "reward_min_speed_kmh", None
                ),
                "reward_safe_speed_kmh": getattr(
                    args.base_config, "reward_safe_speed_kmh", None
                ),
                "training_speed_governor_mps": getattr(
                    args.base_config, "training_speed_governor_mps", None
                ),
                "eval_speed_governor_mps": getattr(
                    args.base_config, "eval_speed_governor_mps", None
                ),
                "map_region_size": getattr(
                    args.base_config, "eval_map_region_size", None
                ),
            },
            "vecnormalize": dict(vecnormalize_metadata),
        },
        "metrics": {
            "episode_reward": mean_std([row["episode_reward"] for row in rows]),
            "episode_length": mean_std([row["episode_length"] for row in rows]),
            "mean_speed_mps": mean_std([row["mean_speed_mps"] for row in rows]),
            "max_speed_mps": mean_std([row["max_speed_mps"] for row in rows]),
            "route_completion": mean_std([row["route_completion"] for row in rows]),
            "success_rate": success_rate,
            "success_available_episodes": success_n,
            "collision_rate": collision_rate,
            "collision_available_episodes": collision_n,
            "out_of_road_rate": out_of_road_rate,
            "out_of_road_available_episodes": out_of_road_n,
            "termination_reason_counts": dict(termination_reason_counts),
            "valid_episodes": sum(
                1 for row in rows if row["episode_length"] > 0
            ),
            "episodes_with_unavailable_metrics": episodes_with_unavailable_metrics,
            "unavailable_metrics": unavailable_metrics,
        },
    }
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    summary = run_evaluation(args)
    print("")
    print("Summary:")
    print(json.dumps(summary["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Export a thin, self-contained artifact bundle for one training run."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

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
from vision.contract import (
    PPO_IMAGE_SHAPE,
    PPO_LIDAR_SHAPE,
    PPO_NAVIGATION_SHAPE,
    PPO_TELEMETRY_DIM,
    PPO_TELEMETRY_DIM_V2,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def export_bundle(
    config: TrainingConfig,
    *,
    model_path: Optional[Path] = None,
    vecnormalize_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Copy the final model/normalization into a minimal run bundle.

    The training directory keeps the native SB3 files and all checkpoints.  The
    bundle contains only the final artifacts plus metadata needed to identify
    the run and the observation contract.
    """

    model_path = Path(
        model_path or config.checkpoint_dir / "final_model.zip"
    )
    vecnormalize_path = Path(
        vecnormalize_path or config.checkpoint_dir / "final_vecnormalize.pkl"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not vecnormalize_path.is_file():
        raise FileNotFoundError(vecnormalize_path)

    if output_dir is None:
        base = config.bundles_dir / f"{config.experiment_name}_{_timestamp()}"
        output_dir = base
        suffix = 1
        while output_dir.exists():
            output_dir = base.with_name(f"{base.name}_{suffix}")
            suffix += 1
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    bundle_model = output_dir / "model.zip"
    bundle_vecnormalize = output_dir / "vecnormalize.pkl"
    shutil.copy2(model_path, bundle_model)
    shutil.copy2(vecnormalize_path, bundle_vecnormalize)

    if config.observation_version == "v4":
        observation_contract: dict[str, Any] = {
            "observation": "metadrive_lidar_state_275",
            "shape": [EXPERT_OBSERVATION_DIM],
            "dtype": "float32",
            "range": [0.0, 1.0],
        }
    elif config.observation_version in ("v5", "v6", "v7", "v8"):
        observation_contract = {
            "image_shape": [84, 84, 3, 1],
            "image_dtype": "uint8",
            "telemetry_dim": 4,
            "waypoints_shape": list(V5_WAYPOINT_SHAPE),
            "gps_imu_dim": V5_GPS_IMU_DIM,
            "traffic_light_dim": V5_TRAFFIC_LIGHT_DIM,
            "vae_checkpoint": (
                str(config.vae_checkpoint)
                if config.vae_checkpoint is not None
                else None
            ),
        }
        if config.observation_version in ("v6", "v7", "v8"):
            observation_contract["navigation_planner_dim"] = NAV_PLANNER_DIM
            observation_contract["navigation_planner_features"] = list(
                NAV_PLANNER_FEATURE_NAMES
            )
        if config.observation_version in ("v7", "v8"):
            observation_contract["lidar_shape"] = [int(config.lidar_num_lasers)]
            observation_contract["lidar_distance_m"] = float(
                config.lidar_distance_m
            )
            observation_contract["obstacle_features_dim"] = OBSTACLE_FEATURE_DIM
            observation_contract["obstacle_feature_names"] = list(
                OBSTACLE_FEATURE_NAMES
            )
        if config.observation_version == "v8":
            observation_contract["lead_vehicle_dim"] = LEAD_VEHICLE_DIM
            observation_contract["lead_vehicle_feature_names"] = list(
                LEAD_VEHICLE_FEATURE_NAMES
            )
    else:
        uses_waypoints = config.observation_version in ("v2", "v3")
        observation_contract = {
            "image_shape": list(PPO_IMAGE_SHAPE),
            "image_dtype": "uint8",
            "image_range": [0, 255],
            "telemetry_dim": (
                PPO_TELEMETRY_DIM_V2
                if uses_waypoints
                else PPO_TELEMETRY_DIM
            ),
            **(
                {"navigation_shape": list(PPO_NAVIGATION_SHAPE)}
                if uses_waypoints
                else {}
            ),
            **(
                {"lidar_shape": list(PPO_LIDAR_SHAPE)}
                if config.observation_version == "v3"
                else {}
            ),
        }

    info: dict[str, Any] = {
        "experiment_name": config.experiment_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.seed,
        "total_timesteps": config.total_timesteps,
        "num_envs": config.num_envs,
        "start_seed": config.start_seed,
        "num_scenarios": config.num_scenarios,
        "store_map": config.store_map,
        "map_region_size": config.map_region_size,
        "checkpoint_frequency": config.checkpoint_frequency,
        "eval_enabled": config.eval_enabled,
        "eval_frequency": config.eval_frequency,
        "n_eval_episodes": config.n_eval_episodes,
        "eval_start_seed": config.eval_start_seed,
        "test_start_seed": config.test_start_seed,
        "test_episodes": config.test_episodes,
        "eval_map_region_size": config.eval_map_region_size,
        "observation_version": config.observation_version,
        "reward_version": config.reward_version,
        "waypoint_scale_m": config.waypoint_scale_m,
        "observation_contract": observation_contract,
        "run_config": config.to_dict(),
        "source": {
            "model": str(model_path.resolve()),
            "vecnormalize": str(vecnormalize_path.resolve()),
        },
        "files": {
            "model": bundle_model.name,
            "vecnormalize": bundle_vecnormalize.name,
        },
        "sha256": {
            "model": _sha256(bundle_model),
            "vecnormalize": _sha256(bundle_vecnormalize),
        },
    }
    if metadata:
        info.update(metadata)

    (output_dir / "run_config.json").write_text(
        json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(info, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_dir


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export a thin DriveMind PPO bundle from final artifacts."
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vecnormalize", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Override the experiment name stored in bundle metadata.",
    )
    args = parser.parse_args(argv)

    config = TrainingConfig()
    if args.experiment_name:
        config.experiment_name = args.experiment_name

    bundle = export_bundle(
        config,
        model_path=args.model,
        vecnormalize_path=args.vecnormalize,
        output_dir=args.output,
    )
    print(bundle)


if __name__ == "__main__":
    main()

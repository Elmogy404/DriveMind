"""Resume the reward-v2/navigation run with safer driving incentives.

The first 200k-step run learned to drive fast but terminated off-road or by
collision in most held-out episodes.  This experiment starts from that run's
best checkpoint and lowers the target/safe speed while increasing lane and
terminal penalties, so PPO can trade speed for route completion.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

from training.config import TrainingConfig
from training.train import train

SOURCE_EXPERIMENT = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation"
EXPERIMENT_NAME = SOURCE_EXPERIMENT + "_safe_resume"


def build_config() -> TrainingConfig:
    return replace(
        TrainingConfig(),
        experiment_name=EXPERIMENT_NAME,
        observation_version="v2",
        reward_version="v2",
        resume_training=True,
        total_timesteps=200_000,
        reward_target_speed_kmh=20.0,
        reward_min_speed_kmh=8.0,
        reward_safe_speed_kmh=30.0,
        reward_overspeed_penalty=1.0,
        reward_lane_penalty=0.25,
        reward_success_bonus=200.0,
        reward_out_of_road_penalty=30.0,
        reward_crash_vehicle_penalty=40.0,
        reward_crash_object_penalty=40.0,
    )


def _seed_new_experiment(config: TrainingConfig) -> None:
    source = config.project_dir / "checkpoints" / SOURCE_EXPERIMENT / "best"
    destination = config.checkpoint_dir
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "best_model.zip", destination / "final_model.zip")
    shutil.copy2(
        source / "best_vecnormalize.pkl",
        destination / "final_vecnormalize.pkl",
    )


def main() -> None:
    config = build_config()
    _seed_new_experiment(config)
    train(config)


if __name__ == "__main__":
    main()

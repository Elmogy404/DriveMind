"""Fine-tune the best consistent-lane v2 policy for safety.

The 200k checkpoint reached ~31.7% route completion but still collided or left
the road in most episodes.  This run starts from that checkpoint and lowers the
target speed while increasing lane and terminal penalties, aiming to trade a
little speed for more completed routes.
"""

from __future__ import annotations

import shutil
from dataclasses import replace

from training.config import TrainingConfig
from training.train import train

SOURCE_EXPERIMENT = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_lane_safe"
EXPERIMENT_NAME = SOURCE_EXPERIMENT + "_safety_ft"


def build_config() -> TrainingConfig:
    return replace(
        TrainingConfig(),
        experiment_name=EXPERIMENT_NAME,
        observation_version="v2",
        reward_version="v2",
        resume_training=True,
        total_timesteps=100_000,
        learning_rate=5e-5,
        ent_coef=0.005,
        reward_target_speed_kmh=20.0,
        reward_min_speed_kmh=8.0,
        reward_safe_speed_kmh=30.0,
        reward_overspeed_penalty=1.0,
        reward_lane_penalty=0.35,
        reward_success_bonus=200.0,
        reward_out_of_road_penalty=70.0,
        reward_crash_vehicle_penalty=80.0,
        reward_crash_object_penalty=80.0,
        checkpoint_frequency=25_000,
        eval_frequency=25_000,
        n_eval_episodes=20,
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

    # Preserve the inherited score so the first, possibly worse, evaluation
    # cannot overwrite the checkpoint we are fine-tuning from.
    best = destination / "best"
    best.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "best_model.zip", best / "best_model.zip")
    shutil.copy2(
        source / "best_vecnormalize.pkl",
        best / "best_vecnormalize.pkl",
    )
    shutil.copy2(
        source / "best_eval_summary.json",
        best / "best_eval_summary.json",
    )


def main() -> None:
    config = build_config()
    _seed_new_experiment(config)
    train(config)


if __name__ == "__main__":
    main()

"""Fine-tune the best original v2 checkpoint with a target-speed cap.

The original reward-v2 run produced its only successful held-out episode at
150k steps.  Later experiments showed that the target-speed progress cap was
the useful safety change, while lane-centred waypoints hurt the learned policy.
This script therefore restores the original road-centre waypoints and resumes
from that 150k checkpoint with progress capped at the target speed and slightly
stronger terminal penalties.
"""

from __future__ import annotations

import shutil
from dataclasses import replace

from training.config import TrainingConfig
from training.train import train

SOURCE_EXPERIMENT = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation"
SOURCE_MODEL = (
    "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_149994_steps.zip"
)
SOURCE_NORMALIZATION = (
    "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_vecnormalize_149994_steps.pkl"
)
EXPERIMENT_NAME = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_speedcap_ft"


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
        reward_target_speed_kmh=30.0,
        reward_min_speed_kmh=10.0,
        reward_safe_speed_kmh=40.0,
        reward_overspeed_penalty=0.5,
        reward_lane_penalty=0.10,
        reward_success_bonus=150.0,
        reward_out_of_road_penalty=40.0,
        reward_crash_vehicle_penalty=50.0,
        reward_crash_object_penalty=50.0,
        checkpoint_frequency=25_000,
        eval_frequency=25_000,
        n_eval_episodes=20,
    )


def _seed_new_experiment(config: TrainingConfig) -> None:
    source = config.project_dir / "checkpoints" / SOURCE_EXPERIMENT
    destination = config.checkpoint_dir
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / SOURCE_MODEL, destination / "final_model.zip")
    shutil.copy2(
        source / SOURCE_NORMALIZATION,
        destination / "final_vecnormalize.pkl",
    )

    # Start with the source checkpoint as the inherited best, including the
    # 20-episode evaluation that found its successful episode.
    best = destination / "best"
    best.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / SOURCE_MODEL, best / "best_model.zip")
    shutil.copy2(
        source / SOURCE_NORMALIZATION,
        best / "best_vecnormalize.pkl",
    )
    source_summary = (
        config.project_dir
        / "logs"
        / SOURCE_EXPERIMENT
        / "analysis"
        / "eval20_150k"
        / "evaluation_summary.json"
    )
    if source_summary.exists():
        shutil.copy2(source_summary, best / "best_eval_summary.json")


def main() -> None:
    config = build_config()
    _seed_new_experiment(config)
    train(config)


if __name__ == "__main__":
    main()

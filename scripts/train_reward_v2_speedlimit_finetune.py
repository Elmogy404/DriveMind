"""Fine-tune the successful v2 checkpoint with a strong dense speed limit.

Earlier safety fine-tunes used a weak overspeed penalty, so the policy's mean
speed stayed above 40 km/h and collisions remained high.  This run keeps the
original road-centre observation and the successful 150k checkpoint, but makes
speeds above 30 km/h expensive enough to dominate the progress reward.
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
EXPERIMENT_NAME = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_speedlimit_ft"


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
        reward_overspeed_penalty=5.0,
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

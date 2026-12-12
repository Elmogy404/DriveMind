"""Train the v3 sensor-fusion PPO policy.

The run is warm-started from the best v2 camera checkpoint so the camera,
telemetry and waypoint branches keep their learned behavior.  Only the new
lidar branch and its fusion columns start from scratch.
"""

from __future__ import annotations

from pathlib import Path

from training.config import TrainingConfig
from training.train import train

V2_EXPERIMENT = Path(
    "checkpoints/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation"
)
V2_CHECKPOINT = (
    V2_EXPERIMENT
    / "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_149994_steps.zip"
)
V2_VECNORMALIZE = (
    V2_EXPERIMENT
    / "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_vecnormalize_149994_steps.pkl"
)


def build_config() -> TrainingConfig:
    return TrainingConfig(
        experiment_name=(
            "ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2"
        ),
        observation_version="v3",
        reward_version="v2",
        warm_start_from=V2_CHECKPOINT,
        warm_start_vecnormalize_from=V2_VECNORMALIZE,
        total_timesteps=150_000,
        training_speed_governor_mps=6.39,
        eval_speed_governor_mps=6.39,
        num_envs=3,
        start_seed=4101,
        num_scenarios=10_000,
        map_region_size=1024,
        horizon=1500,
        reward_target_speed_kmh=23.0,
        reward_min_speed_kmh=12.0,
        reward_safe_speed_kmh=30.0,
        reward_progress_weight=0.50,
        reward_time_penalty=0.02,
        reward_lane_penalty=0.05,
        reward_low_speed_penalty=0.05,
        reward_overspeed_penalty=0.20,
        reward_steering_smoothness_penalty=0.05,
        reward_success_bonus=100.0,
        reward_out_of_road_penalty=20.0,
        reward_crash_vehicle_penalty=30.0,
        reward_crash_object_penalty=30.0,
        reward_crash_sidewalk_penalty=10.0,
        lidar_num_lasers=60,
        lidar_distance_m=50.0,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        checkpoint_frequency=50_000,
        eval_enabled=True,
        eval_frequency=50_000,
        n_eval_episodes=20,
        eval_start_seed=100_000,
        eval_map_region_size=1024,
        export_bundle=True,
    )


if __name__ == "__main__":
    train(build_config())

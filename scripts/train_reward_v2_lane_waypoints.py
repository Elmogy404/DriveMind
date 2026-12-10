"""Fresh reward-v2 run with ego-lane-centred navigation waypoints.

The previous v2 navigation observation aimed at the centre of the whole road.
A vehicle starting in an outer lane therefore received a lateral target one or
more lanes away, which encouraged unnecessary lane changes and off-road
terminations.  This run uses the corrected observation and a balanced reward
that favors lane keeping and completion without reverting to crawling.
"""

from __future__ import annotations

from dataclasses import replace

from training.config import TrainingConfig
from training.train import train

EXPERIMENT_NAME = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_lane"


def build_config() -> TrainingConfig:
    return replace(
        TrainingConfig(),
        experiment_name=EXPERIMENT_NAME,
        observation_version="v2",
        reward_version="v2",
        resume_training=False,
        total_timesteps=250_000,
        reward_target_speed_kmh=30.0,
        reward_min_speed_kmh=10.0,
        reward_safe_speed_kmh=40.0,
        reward_overspeed_penalty=0.5,
        reward_lane_penalty=0.20,
        reward_success_bonus=150.0,
        reward_out_of_road_penalty=30.0,
        reward_crash_vehicle_penalty=40.0,
        reward_crash_object_penalty=40.0,
    )


def main() -> None:
    train(build_config())


if __name__ == "__main__":
    main()

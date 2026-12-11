"""Fresh reward-v2 run with road-centre waypoints and a target-speed cap.

The original v2 150k checkpoint is still the strongest model, but its progress
reward paid for speeds up to twice the target, so it drives fast and crashes.
This run starts from scratch with the original road-centre waypoints (which the
learned policy prefers) and progress reward capped at the target speed.
"""

from __future__ import annotations

from dataclasses import replace

from training.config import TrainingConfig
from training.train import train

EXPERIMENT_NAME = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_speedcap_fresh"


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
        reward_lane_penalty=0.10,
        reward_success_bonus=150.0,
        reward_out_of_road_penalty=40.0,
        reward_crash_vehicle_penalty=50.0,
        reward_crash_object_penalty=50.0,
        n_eval_episodes=20,
    )


def main() -> None:
    train(build_config())


if __name__ == "__main__":
    main()

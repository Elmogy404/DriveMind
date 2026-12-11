"""Fresh reward-v2 run with consistent lane targets and a speed cap.

Two issues in the earlier v2 runs are corrected here:

* Navigation waypoints and the dense lane penalty now both use the ego
  vehicle's lane.  Previously the penalty always measured distance from lane 0,
  so most episodes started with a large artificial lane error.
* Progress reward saturates at the target speed (``max_progress_steps=1`` in
  reward v2), removing the incentive to speed just to farm progress.

The objective is still a normal PPO checkpoint, but with safer incentives and
20 held-out episodes per evaluation so the selected best checkpoint is less
noisy.
"""

from __future__ import annotations

from dataclasses import replace

from training.config import TrainingConfig
from training.train import train

EXPERIMENT_NAME = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_lane_safe"


def build_config() -> TrainingConfig:
    return replace(
        TrainingConfig(),
        experiment_name=EXPERIMENT_NAME,
        observation_version="v2",
        reward_version="v2",
        resume_training=False,
        total_timesteps=300_000,
        reward_target_speed_kmh=30.0,
        reward_min_speed_kmh=10.0,
        reward_safe_speed_kmh=40.0,
        reward_overspeed_penalty=0.5,
        reward_lane_penalty=0.20,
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

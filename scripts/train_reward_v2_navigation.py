"""Start a fresh PPO run with reward v2 and the v2 navigation observation.

This intentionally uses a distinct experiment name so no existing checkpoint or
run is overwritten. Existing v1/legacy artifacts remain untouched.
"""

from __future__ import annotations

from dataclasses import replace

from training.config import TrainingConfig
from training.train import train

EXPERIMENT_NAME = "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation"


def build_config() -> TrainingConfig:
    return replace(
        TrainingConfig(),
        experiment_name=EXPERIMENT_NAME,
        observation_version="v2",
        reward_version="v2",
        resume_training=False,
    )


def main() -> None:
    train(build_config())


if __name__ == "__main__":
    main()

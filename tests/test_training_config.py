"""Tests for effective training-config serialization and defaults."""

from __future__ import annotations

import json
from pathlib import Path

from training.config import TrainingConfig
from training.expert_imitation import v4_training_config


def test_config_round_trip_preserves_paths_and_none(tmp_path: Path):
    original = TrainingConfig(
        experiment_name="round_trip",
        observation_version="v4",
        reward_version="v2",
        warm_start_from=Path("checkpoints/example/model.zip"),
        warm_start_vecnormalize_from=None,
        reward_target_speed_kmh=22.0,
        reward_safe_speed_kmh=31.0,
        eval_speed_governor_mps=6.2,
        test_start_seed=234_567,
        test_episodes=42,
        final_test_enabled=True,
    )
    path = tmp_path / "run_config.json"
    original.save_json(path)

    loaded = TrainingConfig.load_json(path)

    assert loaded.experiment_name == "round_trip"
    assert loaded.observation_version == "v4"
    assert loaded.reward_version == "v2"
    assert loaded.warm_start_from == Path("checkpoints/example/model.zip")
    assert loaded.warm_start_vecnormalize_from is None
    assert loaded.reward_target_speed_kmh == 22.0
    assert loaded.reward_safe_speed_kmh == 31.0
    assert loaded.eval_speed_governor_mps == 6.2
    assert loaded.test_start_seed == 234_567
    assert loaded.test_episodes == 42
    assert isinstance(loaded.project_dir, Path)


def test_config_snapshot_is_json_and_has_separate_test_seeds(tmp_path: Path):
    config = TrainingConfig()
    path = config.save_json(tmp_path / "run_config.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["observation_version"] == "v1"
    assert payload["eval_start_seed"] == 100_000
    assert payload["test_start_seed"] == 200_000
    assert payload["test_start_seed"] != payload["eval_start_seed"]
    assert payload["reward_target_speed_kmh"] == 23.0
    assert payload["reward_safe_speed_kmh"] == 30.0


def test_v4_config_uses_safe_urban_targets_and_fixed_test_split():
    config = v4_training_config()

    assert config.observation_version == "v4"
    assert config.reward_version == "v2"
    assert config.reward_target_speed_kmh == 23.0
    assert config.reward_min_speed_kmh == 12.0
    assert config.reward_safe_speed_kmh == 30.0
    assert config.policy_network == [256, 256]
    assert config.eval_speed_governor_mps == 6.39
    assert config.eval_start_seed == 100_000
    assert config.test_start_seed == 200_000
    assert config.test_episodes == 100


def test_evaluator_restores_config_snapshot_defaults(tmp_path: Path):
    from evaluation.evaluate_ppo import parse_args

    config = TrainingConfig(
        observation_version="v4",
        reward_version="v2",
        horizon=1234,
        start_seed=4101,
        num_scenarios=100,
        eval_speed_governor_mps=5.5,
        reward_target_speed_kmh=21.0,
        reward_safe_speed_kmh=29.0,
    )
    path = config.save_json(tmp_path / "run_config.json")
    args = parse_args(
        [
            "--config-json",
            str(path),
            "--model",
            "model.zip",
            "--vecnormalize",
            "vecnormalize.pkl",
        ]
    )

    assert args.observation_version == "v4"
    assert args.reward_version == "v2"
    assert args.horizon == 1234
    assert args.train_start_seed == 4101
    assert args.train_num_scenarios == 100
    assert args.speed_governor_mps == 5.5
    assert args.base_config.reward_target_speed_kmh == 21.0
    assert args.base_config.reward_safe_speed_kmh == 29.0

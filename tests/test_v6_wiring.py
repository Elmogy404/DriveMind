"""Wiring tests for v6 observation/evaluation/checkpoint metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from environments.navigation_planner import (
    NAV_PLANNER_DIM,
    NAV_PLANNER_FEATURE_NAMES,
)
from environments.obstacle_observation import (
    OBSTACLE_FEATURE_DIM,
    OBSTACLE_FEATURE_NAMES,
)
from training.checkpoint import export_bundle
from training.config import TrainingConfig


def test_v6_config_round_trip_preserves_version_and_vae(tmp_path: Path):
    config = TrainingConfig(
        experiment_name="v6_round_trip",
        observation_version="v6",
        reward_version="v3",
        vae_checkpoint=Path("checkpoints/vae_metadrive/vae.pt"),
    )
    path = config.save_json(tmp_path / "run_config.json")
    loaded = TrainingConfig.load_json(path)
    assert loaded.observation_version == "v6"
    assert loaded.reward_version == "v3"
    assert loaded.vae_checkpoint == Path("checkpoints/vae_metadrive/vae.pt")


def test_evaluator_accepts_v6_and_rejects_steering_assist():
    from evaluation.evaluate_ppo import parse_args

    args = parse_args(
        [
            "--model",
            "model.zip",
            "--vecnormalize",
            "vecnormalize.pkl",
            "--observation-version",
            "v6",
        ]
    )
    assert args.observation_version == "v6"

    with pytest.raises(SystemExit):
        parse_args(
            [
                "--model",
                "model.zip",
                "--vecnormalize",
                "vecnormalize.pkl",
                "--observation-version",
                "v6",
                "--steering-assist-weight",
                "0.5",
            ]
        )


def test_export_bundle_records_v6_planner_contract(tmp_path: Path):
    model_path = tmp_path / "model.zip"
    vec_path = tmp_path / "vecnormalize.pkl"
    model_path.write_bytes(b"model")
    vec_path.write_bytes(b"vec")
    config = TrainingConfig(
        experiment_name="v6_bundle",
        observation_version="v6",
        reward_version="v3",
        vae_checkpoint=Path("checkpoints/vae_metadrive/vae.pt"),
    )
    output_dir = tmp_path / "bundle"
    export_bundle(
        config,
        model_path=model_path,
        vecnormalize_path=vec_path,
        output_dir=output_dir,
    )
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    contract = metadata["observation_contract"]
    assert contract["navigation_planner_dim"] == NAV_PLANNER_DIM
    assert contract["navigation_planner_features"] == list(
        NAV_PLANNER_FEATURE_NAMES
    )


def test_v7_config_round_trip_and_evaluator_acceptance(tmp_path: Path):
    config = TrainingConfig(
        experiment_name="v7_round_trip",
        observation_version="v7",
        reward_version="v3",
        vae_checkpoint=Path("checkpoints/vae_metadrive/vae.pt"),
    )
    path = config.save_json(tmp_path / "run_config.json")
    loaded = TrainingConfig.load_json(path)
    assert loaded.observation_version == "v7"

    from evaluation.evaluate_ppo import parse_args

    args = parse_args(
        [
            "--model",
            "model.zip",
            "--vecnormalize",
            "vecnormalize.pkl",
            "--observation-version",
            "v7",
        ]
    )
    assert args.observation_version == "v7"

    with pytest.raises(SystemExit):
        parse_args(
            [
                "--model",
                "model.zip",
                "--vecnormalize",
                "vecnormalize.pkl",
                "--observation-version",
                "v7",
                "--steering-assist-weight",
                "0.5",
            ]
        )


def test_export_bundle_records_v7_lidar_and_obstacle_contract(tmp_path: Path):
    model_path = tmp_path / "model.zip"
    vec_path = tmp_path / "vecnormalize.pkl"
    model_path.write_bytes(b"model")
    vec_path.write_bytes(b"vec")
    config = TrainingConfig(
        experiment_name="v7_bundle",
        observation_version="v7",
        reward_version="v3",
        vae_checkpoint=Path("checkpoints/vae_metadrive/vae.pt"),
    )
    output_dir = tmp_path / "bundle"
    export_bundle(
        config,
        model_path=model_path,
        vecnormalize_path=vec_path,
        output_dir=output_dir,
    )
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    contract = metadata["observation_contract"]
    assert contract["navigation_planner_dim"] == NAV_PLANNER_DIM
    assert contract["lidar_shape"] == [60]
    assert contract["obstacle_features_dim"] == OBSTACLE_FEATURE_DIM
    assert contract["obstacle_feature_names"] == list(OBSTACLE_FEATURE_NAMES)

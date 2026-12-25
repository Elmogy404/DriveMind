"""Integration tests for v7 observation contract (v6 + lidar/obstacles)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from environments.navigation_planner import NAV_PLANNER_DIM
from environments.obstacle_observation import OBSTACLE_FEATURE_DIM
from environments.rl_v6_env import RLV6Env
from environments.rl_v7_env import RLV7Env
from training_env import create_training_env, make_env

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


@requires_metadrive
def test_v7_environment_contract():
    env = RLV7Env(
        {
            "num_scenarios": 1,
            "start_seed": 4101,
            "horizon": 5,
            "map_region_size": 512,
        },
        reward_version="v3",
    )
    try:
        obs, _info = env.reset(seed=4101, options={"scenario_index": 0})
        assert set(obs) == {
            "image",
            "telemetry",
            "waypoints",
            "gps_imu",
            "traffic_light",
            "navigation_planner",
            "lidar",
            "obstacle_features",
        }
        assert obs["lidar"].shape == (60,)
        assert obs["lidar"].dtype == np.float32
        assert obs["lidar"].min() >= 0.0 and obs["lidar"].max() <= 1.0
        assert obs["obstacle_features"].shape == (OBSTACLE_FEATURE_DIM,)
        assert obs["obstacle_features"].dtype == np.float32
        assert np.all(np.isfinite(obs["obstacle_features"]))
        assert obs["obstacle_features"][8] == pytest.approx(1.0)
        assert env.observation_space.contains(obs)

        next_obs, reward, terminated, truncated, _info = env.step(
            np.zeros(2, dtype=np.float32)
        )
        assert env.observation_space.contains(next_obs)
        assert np.isfinite(reward)
        assert not (terminated and truncated)
    finally:
        env.close()


@requires_metadrive
def test_v6_environment_does_not_gain_lidar_keys():
    env = RLV6Env(
        {
            "num_scenarios": 1,
            "start_seed": 4101,
            "horizon": 2,
            "map_region_size": 512,
        },
        reward_version="v3",
    )
    try:
        obs, _info = env.reset(seed=4101, options={"scenario_index": 0})
        assert "lidar" not in obs
        assert "obstacle_features" not in obs
        assert "navigation_planner" in obs
        assert env.observation_space["navigation_planner"].shape == (
            NAV_PLANNER_DIM,
        )
    finally:
        env.close()


@requires_metadrive
def test_v7_training_env_contract_and_normalization_keys():
    from training.config import TrainingConfig

    config = TrainingConfig(
        observation_version="v7",
        reward_version="v3",
        num_envs=1,
        num_scenarios=1,
        start_seed=4101,
        horizon=2,
        map_region_size=512,
        store_map=False,
        normalize_observations=True,
    )
    env = make_env(config)()
    try:
        assert env.observation_space["lidar"].shape == (60,)
        assert env.observation_space["obstacle_features"].shape == (
            OBSTACLE_FEATURE_DIM,
        )
    finally:
        env.close()

    vec_env = create_training_env(config)
    try:
        assert vec_env.norm_obs_keys == [
            "telemetry",
            "waypoints",
            "gps_imu",
            "traffic_light",
            "navigation_planner",
            "obstacle_features",
        ]
        obs = vec_env.reset()
        assert set(obs) == set(vec_env.observation_space.spaces)
    finally:
        vec_env.close()

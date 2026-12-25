"""Integration tests for v8 observation contract (v7 + lead vehicle)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from environments.lead_vehicle_observation import LEAD_VEHICLE_DIM
from environments.rl_v7_env import RLV7Env
from environments.rl_v8_env import RLV8Env
from training_env import create_training_env, make_env

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


@requires_metadrive
def test_v8_environment_contract():
    env = RLV8Env(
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
            "lead_vehicle",
        }
        assert obs["lead_vehicle"].shape == (LEAD_VEHICLE_DIM,)
        assert obs["lead_vehicle"].dtype == np.float32
        assert np.all(np.isfinite(obs["lead_vehicle"]))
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
def test_v7_environment_does_not_gain_lead_key():
    env = RLV7Env(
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
        assert "lead_vehicle" not in obs
        assert "lidar" in obs
    finally:
        env.close()


@requires_metadrive
def test_v8_training_env_contract_and_normalization_keys():
    from training.config import TrainingConfig

    config = TrainingConfig(
        observation_version="v8",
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
        assert env.observation_space["lead_vehicle"].shape == (
            LEAD_VEHICLE_DIM,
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
            "lead_vehicle",
        ]
        obs = vec_env.reset()
        assert set(obs) == set(vec_env.observation_space.spaces)
    finally:
        vec_env.close()

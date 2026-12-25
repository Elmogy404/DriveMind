"""Integration tests for the v6 observation contract."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from environments.navigation_planner import NAV_PLANNER_DIM
from environments.rl_v5_env import RLV5Env
from environments.rl_v6_env import RLV6Env
from training_env import create_training_env, make_env

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


@requires_metadrive
def test_v6_environment_contract_and_planner_values():
    env = RLV6Env(
        {
            "num_scenarios": 1,
            "start_seed": 4101,
            "horizon": 5,
            "map_region_size": 512,
        },
        reward_version="v3",
    )
    try:
        obs, info = env.reset(seed=4101, options={"scenario_index": 0})
        assert set(obs) == {
            "image",
            "telemetry",
            "waypoints",
            "gps_imu",
            "traffic_light",
            "navigation_planner",
        }
        assert obs["navigation_planner"].shape == (NAV_PLANNER_DIM,)
        assert obs["navigation_planner"].dtype == np.float32
        assert np.all(np.isfinite(obs["navigation_planner"]))
        assert env.observation_space.contains(obs)
        assert info["drivemind_scenario_index"] == 0

        next_obs, reward, terminated, truncated, info = env.step(
            np.zeros(2, dtype=np.float32)
        )
        assert env.observation_space.contains(next_obs)
        assert np.all(np.isfinite(next_obs["navigation_planner"]))
        assert np.isfinite(reward)
        assert not (terminated and truncated)
    finally:
        env.close()


@requires_metadrive
def test_v5_environment_contract_is_unchanged():
    env = RLV5Env(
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
        }
        assert env.observation_space.contains(obs)
    finally:
        env.close()


@requires_metadrive
def test_v6_training_env_contract_and_normalization_keys():
    from training.config import TrainingConfig

    config = TrainingConfig(
        observation_version="v6",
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
        assert "navigation_planner" in env.observation_space.spaces
        assert env.observation_space["navigation_planner"].shape == (
            NAV_PLANNER_DIM,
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
        ]
        obs = vec_env.reset()
        assert set(obs) == set(vec_env.observation_space.spaces)
    finally:
        vec_env.close()

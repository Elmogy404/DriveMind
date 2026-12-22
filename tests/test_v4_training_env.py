"""Smoke tests for the v4 lidar/state training environment and normalization."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from gymnasium import spaces

from training.expert_imitation import v4_training_config
from training_env import create_training_env, make_env

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


@requires_metadrive
def test_make_env_v4_returns_box_observation():
    config = v4_training_config(
        num_envs=1,
        num_scenarios=2,
        start_seed=4101,
        horizon=5,
        map_region_size=512,
        training_speed_governor_mps=6.39,
    )
    env = make_env(config)()
    try:
        assert isinstance(env.observation_space, spaces.Box)
        assert env.observation_space.shape == (275,)
        obs, info = env.reset(seed=4101, options={"scenario_index": 0})
        assert obs.shape == (275,)
        assert obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        next_obs, reward, terminated, truncated, info = env.step(
            np.zeros(2, dtype=np.float32)
        )
        assert next_obs.shape == (275,)
        assert np.isfinite(reward)
    finally:
        env.close()


@requires_metadrive
def test_v4_vecnormalize_uses_box_stats_not_dict():
    config = v4_training_config(
        num_envs=1,
        num_scenarios=2,
        start_seed=4101,
        horizon=5,
        map_region_size=512,
        training_speed_governor_mps=6.39,
    )
    env = create_training_env(config)
    try:
        assert env.norm_obs_keys is None
        assert not isinstance(env.obs_rms, dict)
        obs = env.reset()
        assert obs.shape == (1, 275)
        assert env.obs_rms.count > 0
    finally:
        env.close()

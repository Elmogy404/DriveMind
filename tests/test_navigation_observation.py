"""Integration smoke test for the v2 navigation observation contract."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from environments import DriveMindEnv

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


@requires_metadrive
def test_v2_environment_returns_local_waypoints():
    env = DriveMindEnv(
        {"num_scenarios": 1, "start_seed": 4101, "horizon": 2},
        navigation_observation=True,
        reward_version="v2",
    )
    try:
        obs, _info = env.reset(options={"scenario_index": 0})

        assert set(obs) == {"image", "telemetry", "navigation"}
        assert obs["telemetry"].shape == (4,)
        assert obs["navigation"].shape == (3, 3)
        assert obs["navigation"].dtype == np.float32
        assert np.all(np.isfinite(obs["navigation"]))
        assert np.all(obs["navigation"][:, 2] == 1.0)
        assert env.observation_space.contains(obs)

        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)

        assert np.isfinite(reward)
        assert env.observation_space.contains(obs)
        assert "reward_total" in info
        assert "reward_progress" in info
        assert not (terminated and truncated)
    finally:
        env.close()

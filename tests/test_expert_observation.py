"""Tests for the 275-d privileged observation contract (v4)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from environments import DriveMindEnv
from environments.expert_observation import (
    EXPERT_OBSERVATION_DIM,
    ExpertObservationError,
    correct_expert_observation,
)

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


def test_correction_flips_only_the_two_navigation_lateral_indices():
    raw = np.linspace(0.0, 1.0, EXPERT_OBSERVATION_DIM, dtype=np.float32)
    corrected = correct_expert_observation(raw)

    assert corrected is not raw
    assert corrected.dtype == np.float32
    expected = raw.copy()
    expected[10] = 1.0 - raw[10]
    expected[15] = 1.0 - raw[15]
    np.testing.assert_allclose(corrected, expected)
    # Input must not be mutated.
    np.testing.assert_allclose(raw, np.linspace(0.0, 1.0, EXPERT_OBSERVATION_DIM))


def test_correction_rejects_wrong_shape_and_non_finite_values():
    with pytest.raises(ExpertObservationError, match="shape"):
        correct_expert_observation(np.zeros(274, dtype=np.float32))

    bad = np.zeros(EXPERT_OBSERVATION_DIM, dtype=np.float32)
    bad[3] = np.nan
    with pytest.raises(ExpertObservationError, match="NaN/inf"):
        correct_expert_observation(bad)


@requires_metadrive
def test_v4_environment_matches_expert_corrected_observation():
    from metadrive.examples import expert

    env = DriveMindEnv(
        {
            "num_scenarios": 1,
            "start_seed": 4101,
            "horizon": 5,
            "map_region_size": 512,
        },
        reward_version="v2",
        expert_observation=True,
    )
    try:
        assert env.is_expert_observation
        assert env.observation_space.shape == (EXPERT_OBSERVATION_DIM,)
        obs, _info = env.reset(seed=4101, options={"scenario_index": 0})
        assert obs.shape == (EXPERT_OBSERVATION_DIM,)
        assert obs.dtype == np.float32
        assert 0.0 <= float(obs.min()) and float(obs.max()) <= 1.0

        _action, expert_obs = expert(
            env._env.agent,
            deterministic=True,
            need_obs=True,
        )
        np.testing.assert_allclose(obs, expert_obs.reshape(-1), atol=1e-6)

        next_obs, _reward, _terminated, _truncated, _info = env.step(
            np.zeros(2, dtype=np.float32)
        )
        assert env.observation_space.contains(next_obs)
    finally:
        env.close()

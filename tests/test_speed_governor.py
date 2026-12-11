"""Tests for the optional inference-time speed governor."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.evaluate_ppo import apply_speed_governor


def test_governor_leaves_action_alone_below_cap():
    action = np.array([0.25, 0.6], dtype=np.float32)

    governed = apply_speed_governor(action, speed_mps=5.0, cap_mps=6.94)

    np.testing.assert_allclose(governed, action)


def test_governor_brakes_and_preserves_steering_above_cap():
    action = np.array([-0.4, 0.9], dtype=np.float32)

    governed = apply_speed_governor(action, speed_mps=10.0, cap_mps=6.94)

    assert governed[0] == pytest.approx(-0.4)
    assert governed[1] == pytest.approx(-1.0)
    assert governed[0] == action[0]
    assert action[1] == 0.9


def test_governor_never_increases_throttle():
    action = np.array([0.0, -0.5], dtype=np.float32)

    governed = apply_speed_governor(action, speed_mps=8.0, cap_mps=6.94)

    assert governed[1] == pytest.approx(-0.5)


def test_governor_rejects_wrong_action_shape():
    with pytest.raises(ValueError, match=r"\(2,\) action"):
        apply_speed_governor([0.0], speed_mps=1.0, cap_mps=2.0)

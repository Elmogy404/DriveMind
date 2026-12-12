"""Tests for the optional inference-time speed governor."""

from __future__ import annotations

import numpy as np
import pytest

from environments import DriveMindEnv
from evaluation.evaluate_ppo import apply_aeb, apply_speed_governor, waypoint_steering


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


def test_waypoint_steering_is_zero_for_straight_ahead():
    navigation = np.array([[0.5, 0.0, 1.0]], dtype=np.float32)

    assert waypoint_steering(navigation, gain=2.0) == pytest.approx(0.0)


def test_waypoint_steering_turns_toward_lateral_offset():
    navigation = np.array([[0.5, 0.1, 1.0]], dtype=np.float32)

    steering = waypoint_steering(navigation, gain=2.0)

    assert steering == pytest.approx(2.0 * np.arctan2(10.0, 50.0))


def test_waypoint_steering_skips_invalid_and_close_points():
    navigation = np.array(
        [
            [0.01, 0.0, 1.0],
            [0.5, 0.0, 0.0],
            [0.5, -0.1, 1.0],
        ],
        dtype=np.float32,
    )

    steering = waypoint_steering(navigation, gain=2.0)

    assert steering == pytest.approx(2.0 * np.arctan2(-10.0, 50.0))


def test_waypoint_steering_is_clipped():
    navigation = np.array([[0.1, 1.0, 1.0]], dtype=np.float32)

    assert waypoint_steering(navigation, gain=100.0) == pytest.approx(1.0)


def test_aeb_brakes_below_distance_threshold():
    action = np.array([0.2, 0.7], dtype=np.float32)

    braked = apply_aeb(
        action,
        front_distance_m=5.0,
        speed_mps=7.0,
        distance_m=8.0,
        ttc_s=1.2,
        brake_throttle=-0.8,
    )

    assert braked[0] == pytest.approx(0.2)
    assert braked[1] == pytest.approx(-0.8)
    assert action[1] == 0.7


def test_aeb_brakes_below_ttc_threshold():
    action = np.array([0.0, 0.5], dtype=np.float32)

    braked = apply_aeb(
        action,
        front_distance_m=7.0,
        speed_mps=10.0,
        distance_m=5.0,
        ttc_s=1.0,
        brake_throttle=-0.6,
    )

    assert braked[1] == pytest.approx(-0.6)


def test_aeb_leaves_action_alone_when_clear():
    action = np.array([0.1, 0.4], dtype=np.float32)

    braked = apply_aeb(
        action,
        front_distance_m=20.0,
        speed_mps=5.0,
        distance_m=8.0,
        ttc_s=1.2,
        brake_throttle=-0.8,
    )

    np.testing.assert_allclose(braked, action)


def test_training_env_governor_matches_inference_rule():
    env = DriveMindEnv.__new__(DriveMindEnv)
    env._speed_governor_mps = 6.39
    env._get_vehicle = lambda: type("V", (), {"speed": 10.0})()
    action = np.array([0.2, 0.9], dtype=np.float32)

    governed = env._apply_speed_governor(action)

    expected = apply_speed_governor(action, speed_mps=10.0, cap_mps=6.39)
    np.testing.assert_allclose(governed, expected)
    assert action[1] == pytest.approx(0.9)

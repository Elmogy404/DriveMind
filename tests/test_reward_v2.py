"""Unit tests for the opt-in reward-v2 components."""

from __future__ import annotations

import math

import pytest

from environments.reward import RewardV2, RewardV2Config


def compute_dense(
    *,
    route_delta: float = 0.0,
    total_length: float = 100.0,
    speed_mps: float = 10.0,
    lateral_m: float = 0.0,
    lane_width_m: float = 4.0,
    steering_delta: float = 0.0,
    max_speed_kmh: float = 80.0,
    dt: float = 0.1,
):
    reward = RewardV2()
    return reward.compute(
        info={},
        speed_mps=speed_mps,
        route_completion=route_delta,
        previous_route_completion=0.0,
        total_length_m=total_length,
        lateral_m=lateral_m,
        lane_width_m=lane_width_m,
        steering_delta=steering_delta,
        max_speed_kmh=max_speed_kmh,
        dt=dt,
        terminated=False,
    )


def test_config_rejects_inverted_speed_targets():
    with pytest.raises(ValueError, match="min_speed_kmh"):
        RewardV2Config(target_speed_kmh=20.0, min_speed_kmh=30.0)
    with pytest.raises(ValueError, match="safe_speed_kmh"):
        RewardV2Config(target_speed_kmh=40.0, safe_speed_kmh=30.0)


def test_config_rejects_negative_coefficients():
    with pytest.raises(ValueError, match="progress_weight"):
        RewardV2Config(progress_weight=-0.1)


def test_progress_is_capped_and_bounded():
    result = compute_dense(route_delta=1.0, total_length=10_000.0)
    assert result.progress == pytest.approx(0.5)
    assert math.isfinite(result.total)


def test_progress_is_zero_without_route_delta():
    result = compute_dense(route_delta=0.0)
    assert result.progress == 0.0


def test_progress_saturates_at_target_speed():
    target_mps = RewardV2Config().target_speed_kmh / 3.6
    at_target = compute_dense(route_delta=target_mps * 0.1 / 100.0)
    above_target = compute_dense(route_delta=2.0 * target_mps * 0.1 / 100.0)

    assert at_target.progress == pytest.approx(0.5)
    assert above_target.progress == pytest.approx(at_target.progress)


def test_low_speed_and_overspeed_are_penalized_separately():
    slow = compute_dense(speed_mps=1.0)
    fast = compute_dense(speed_mps=25.0)
    assert slow.low_speed < 0.0
    assert slow.overspeed == 0.0
    assert fast.overspeed < 0.0
    assert fast.low_speed == 0.0


def test_lane_and_steering_penalties_are_signed():
    result = compute_dense(lateral_m=2.0, steering_delta=0.6)
    assert result.lane < 0.0
    assert result.smoothness < 0.0
    assert result.total == pytest.approx(
        result.progress
        + result.time
        + result.lane
        + result.low_speed
        + result.overspeed
        + result.smoothness
        + result.terminal
    )


@pytest.mark.parametrize(
    "flag,expected",
    [
        ("arrive_dest", 100.0),
        ("out_of_road", -20.0),
        ("out_of_route", -20.0),
        ("crash_vehicle", -30.0),
        ("crash_object", -30.0),
        ("crash_sidewalk", -10.0),
        ("crash_human", -30.0),
        ("crash", -30.0),
    ],
)
def test_terminal_flags_replace_dense_reward(flag, expected):
    result = RewardV2().compute(
        info={flag: True},
        speed_mps=10.0,
        route_completion=0.0,
        previous_route_completion=0.0,
        total_length_m=100.0,
        lateral_m=0.0,
        lane_width_m=4.0,
        steering_delta=0.0,
        max_speed_kmh=80.0,
        dt=0.1,
        terminated=True,
    )
    assert result.total == pytest.approx(expected)
    assert result.terminal == pytest.approx(expected)
    assert result.progress == 0.0
    assert result.time == 0.0


def test_success_has_priority_over_crash_flags():
    result = RewardV2().compute(
        info={"arrive_dest": True, "crash": True},
        speed_mps=0.0,
        route_completion=1.0,
        previous_route_completion=0.9,
        total_length_m=100.0,
        lateral_m=0.0,
        lane_width_m=4.0,
        steering_delta=0.0,
        max_speed_kmh=80.0,
        dt=0.1,
        terminated=True,
    )
    assert result.total == pytest.approx(100.0)


def test_info_breakdown_keys_are_stable():
    info = compute_dense().as_info()
    assert set(info) == {
        "reward_progress",
        "reward_time",
        "reward_lane",
        "reward_low_speed",
        "reward_overspeed",
        "reward_smoothness",
        "reward_terminal",
        "reward_total",
    }

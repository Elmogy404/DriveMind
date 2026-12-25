"""Unit tests for reward v3 (urban speed/route/lane/rule shaping)."""

from __future__ import annotations

import math

import pytest

from environments.reward_v3 import RewardV3, RewardV3Config


def compute_dense(**overrides):
    kwargs = dict(
        info={},
        speed_mps=25.0 / 3.6,
        route_completion=0.0,
        previous_route_completion=0.0,
        total_length_m=100.0,
        lateral_m=0.0,
        lane_width_m=3.5,
        heading_error_rad=0.0,
        steering_delta=0.0,
        traffic_light_red=False,
        traffic_light_violation=False,
        dt=0.1,
        terminated=False,
    )
    kwargs.update(overrides)
    return RewardV3().compute(**kwargs)


def test_reward_v3_defaults_match_target_speed_bounds():
    config = RewardV3Config()
    assert config.target_speed_kmh == 25.0
    assert config.min_speed_kmh == 20.0
    assert config.max_speed_kmh == 35.0


def test_reward_v3_rejects_bad_speed_bounds():
    with pytest.raises(ValueError, match="speed bounds"):
        RewardV3Config(target_speed_kmh=20.0, min_speed_kmh=25.0)


def test_speed_reward_peaks_at_target_and_penalizes_stop_and_overspeed():
    target = compute_dense(speed_mps=25.0 / 3.6)
    stopped = compute_dense(speed_mps=1.0)
    fast = compute_dense(speed_mps=45.0 / 3.6)

    assert target.speed > 0.0
    assert stopped.stop < 0.0
    assert stopped.speed == 0.0
    assert fast.overspeed < 0.0
    assert fast.speed == 0.0


def test_progress_is_capped_and_bounded():
    result = compute_dense(
        route_completion=1.0,
        previous_route_completion=0.0,
        total_length_m=10_000.0,
    )
    assert result.progress == pytest.approx(0.5)
    assert math.isfinite(result.total)


def test_lane_heading_and_steering_penalties_are_negative():
    result = compute_dense(
        lateral_m=1.75,
        heading_error_rad=math.pi / 2,
        steering_delta=0.6,
    )
    assert result.lane < 0.0
    assert result.heading < 0.0
    assert result.smoothness < 0.0


def test_progress_is_gated_by_lane_and_heading_alignment():
    centered = compute_dense(
        route_completion=0.01,
        previous_route_completion=0.0,
        total_length_m=100.0,
    )
    near_edge = compute_dense(
        route_completion=0.01,
        previous_route_completion=0.0,
        total_length_m=100.0,
        lateral_m=1.75,
        lane_width_m=3.5,
    )
    assert centered.progress == pytest.approx(0.5)
    assert 0.0 < near_edge.progress < centered.progress


def test_speed_reward_is_triangular_and_overspeed_is_penalized():
    target = compute_dense(speed_mps=25.0 / 3.6)
    midway = compute_dense(speed_mps=30.0 / 3.6)
    over = compute_dense(speed_mps=45.0 / 3.6)
    assert target.speed > midway.speed > 0.0
    assert over.overspeed < -0.05


def test_red_light_violation_and_red_light_speeding_are_penalized():
    flagged = compute_dense(traffic_light_violation=True)
    running_red = compute_dense(
        speed_mps=25.0 / 3.6, traffic_light_red=True
    )
    assert flagged.traffic_rule == -20.0
    assert running_red.traffic_rule == -20.0


@pytest.mark.parametrize(
    "flag,expected",
    [
        ("arrive_dest", 100.0),
        ("out_of_road", -20.0),
        ("crash_vehicle", -30.0),
        ("crash_object", -30.0),
        ("crash_sidewalk", -10.0),
        ("crash", -30.0),
    ],
)
def test_terminal_flags_replace_dense_reward(flag, expected):
    result = RewardV3().compute(
        info={flag: True},
        speed_mps=25.0 / 3.6,
        route_completion=0.0,
        previous_route_completion=0.0,
        total_length_m=100.0,
        lateral_m=0.0,
        lane_width_m=3.5,
        heading_error_rad=0.0,
        steering_delta=0.0,
        dt=0.1,
        terminated=True,
    )
    assert result.total == pytest.approx(expected)
    assert result.terminal == pytest.approx(expected)
    assert result.progress == 0.0


def test_breakdown_info_keys_are_stable():
    keys = set(compute_dense().as_info())
    assert keys == {
        "reward_progress",
        "reward_speed",
        "reward_time",
        "reward_lane",
        "reward_heading",
        "reward_stop",
        "reward_overspeed",
        "reward_smoothness",
        "reward_yaw_rate",
        "reward_lead_following",
        "reward_traffic_rule",
        "reward_terminal",
        "reward_total",
    }


def test_optional_yaw_and_lead_penalties_only_apply_when_configured():
    default = compute_dense(
        yaw_rate_radps=1.0,
        lead_gap_m=1.0,
        lead_closing_speed_mps=5.0,
    )
    assert default.yaw_rate == 0.0
    assert default.lead_following == 0.0

    config = RewardV3Config(
        yaw_rate_penalty=0.05,
        lead_following_penalty=0.35,
        lead_safe_headway_s=2.0,
        lead_min_gap_m=4.0,
    )
    result = RewardV3(config).compute(
        info={},
        speed_mps=25.0 / 3.6,
        route_completion=0.0,
        previous_route_completion=0.0,
        total_length_m=100.0,
        lateral_m=0.0,
        lane_width_m=3.5,
        heading_error_rad=0.0,
        steering_delta=0.0,
        yaw_rate_radps=1.0,
        lead_gap_m=1.0,
        lead_closing_speed_mps=5.0,
        dt=0.1,
        terminated=False,
    )
    assert result.yaw_rate < 0.0
    assert result.lead_following < 0.0
    assert result.lead_following == pytest.approx(-0.35)

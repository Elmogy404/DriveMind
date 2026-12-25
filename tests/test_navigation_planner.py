"""Unit tests for v6 route-aware navigation planner features."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from environments.navigation_planner import (
    NAV_PLANNER_DIM,
    NAV_PLANNER_FEATURE_NAMES,
    RoutePlannerExtractor,
)


class _StraightLane:
    def __init__(self, start, end, width=3.5, index=("A", "B", 0)):
        self.start = np.asarray(start, dtype=np.float64)
        self.end = np.asarray(end, dtype=np.float64)
        self.width = float(width)
        self.index = index
        delta = self.end - self.start
        self.length = float(np.linalg.norm(delta))
        self.heading = math.atan2(float(delta[1]), float(delta[0]))
        self.direction = delta / max(self.length, 1e-9)
        self.direction_lateral = np.array(
            [self.direction[1], -self.direction[0]], dtype=np.float64
        )

    def position(self, longitudinal, lateral):
        return (
            self.start
            + float(longitudinal) * self.direction
            + float(lateral) * self.direction_lateral
        )

    def local_coordinates(self, position):
        delta = np.asarray(position, dtype=np.float64) - self.start
        long = float(np.dot(delta, self.direction))
        lateral = float(np.dot(delta, self.direction_lateral))
        return long, lateral

    def heading_theta_at(self, _longitudinal):
        return self.heading


class _ArcLane:
    """Left-curving circular arc starting at the origin heading east."""

    def __init__(self, radius=10.0, length=20.0, width=3.5):
        self.radius = float(radius)
        self.length = float(length)
        self.width = float(width)
        self.index = ("A", "B", 0)
        self.start = np.array([0.0, 0.0], dtype=np.float64)
        self.center = np.array([0.0, self.radius], dtype=np.float64)
        self.end = self.position(self.length, 0.0)

    def position(self, longitudinal, lateral):
        phi = float(longitudinal) / self.radius
        radial = self.radius - float(lateral)
        return np.array(
            [radial * math.sin(phi), self.radius - radial * math.cos(phi)],
            dtype=np.float64,
        )

    def local_coordinates(self, position):
        point = np.asarray(position, dtype=np.float64)
        rel = point - self.center
        phi = math.atan2(float(rel[0]), float(-rel[1]))
        long = phi * self.radius
        lateral = self.radius - float(np.linalg.norm(rel))
        return long, lateral

    def heading_theta_at(self, longitudinal):
        return float(longitudinal) / self.radius


class _Vehicle:
    def __init__(self, position, heading_theta, navigation, lane=None, lane_index=None):
        self.position = np.asarray(position, dtype=np.float64)
        self.heading_theta = float(heading_theta)
        self.navigation = navigation
        self.lane = lane
        self.lane_index = lane_index

    def convert_to_local_coordinates(self, delta, _origin):
        # Standard heading frame, matching MetaDrive's left-positive local frame.
        delta = np.asarray(delta, dtype=np.float64).reshape(-1)[:2]
        c = math.cos(self.heading_theta)
        s = math.sin(self.heading_theta)
        forward = c * delta[0] + s * delta[1]
        lateral = -s * delta[0] + c * delta[1]
        return np.array([forward, lateral], dtype=np.float64)


def _navigation(lanes, checkpoints, *, total_length=None, completion=0.0):
    graph = {}
    for lane, start, end in zip(lanes, checkpoints[:-1], checkpoints[1:]):
        graph.setdefault(start, {})[end] = [lane]
    first = lanes[0]
    return SimpleNamespace(
        checkpoints=list(checkpoints),
        current_road=SimpleNamespace(start_node=checkpoints[0], end_node=checkpoints[1]),
        map=SimpleNamespace(road_network=SimpleNamespace(graph=graph)),
        current_ref_lanes=[first],
        total_length=float(
            sum(lane.length for lane in lanes)
            if total_length is None
            else total_length
        ),
        route_completion=float(completion),
        get_checkpoints=lambda: (lanes[0].end, lanes[-1].end),
    )


def _extract(vehicle, **kwargs):
    result = RoutePlannerExtractor().extract(vehicle, **kwargs)
    assert result.shape == (NAV_PLANNER_DIM,)
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))
    return result


def test_feature_names_and_dimension_are_stable():
    assert NAV_PLANNER_DIM == 11
    assert len(NAV_PLANNER_FEATURE_NAMES) == NAV_PLANNER_DIM
    assert NAV_PLANNER_FEATURE_NAMES[0] == "next_waypoint_forward"
    assert NAV_PLANNER_FEATURE_NAMES[10] == "route_valid"


def test_straight_route_planner_features():
    lane = _StraightLane((0.0, 0.0), (60.0, 0.0))
    nav = _navigation([lane], ["A", "B"], total_length=60.0, completion=10.0 / 60.0)
    vehicle = _Vehicle((10.0, 0.0), 0.0, nav, lane=lane, lane_index=lane.index)

    result = _extract(vehicle, route_completion=10.0 / 60.0)

    assert result[0] == pytest.approx(4.0 / 100.0, abs=1e-5)  # forward
    assert result[1] == pytest.approx(0.0, abs=1e-5)  # lateral
    assert result[2] == pytest.approx(4.0 / 100.0, abs=1e-5)  # next distance
    assert result[3] == pytest.approx(50.0 / 100.0, abs=1e-5)  # destination distance
    assert result[4] == pytest.approx(0.0, abs=1e-5)  # heading error
    assert result[5] == pytest.approx(0.0, abs=1e-5)  # curvature
    assert result[6] == pytest.approx(1.0)  # no turn sentinel
    assert result[7] == pytest.approx(0.0)
    assert result[8] == pytest.approx(1.0)  # next waypoint valid
    assert result[9] == pytest.approx(0.0)  # no turn
    assert result[10] == pytest.approx(1.0)  # route valid


def test_left_and_right_turns_report_distance_direction_and_sign():
    for end_point, expected_sign in [((30.0, 30.0), 1.0), ((30.0, -30.0), -1.0)]:
        first = _StraightLane((0.0, 0.0), (30.0, 0.0), index=("A", "B", 0))
        second = _StraightLane((30.0, 0.0), end_point, index=("B", "C", 0))
        nav = _navigation([first, second], ["A", "B", "C"])
        vehicle = _Vehicle(
            (10.0, 0.0), 0.0, nav, lane=first, lane_index=first.index
        )

        result = _extract(vehicle, route_completion=10.0 / 60.0)

        # Turn starts at the road junction 20 m ahead of x=10.
        assert result[6] == pytest.approx(20.0 / 60.0, abs=1e-3)
        assert result[9] == pytest.approx(1.0)
        assert np.sign(result[7]) == expected_sign
        assert abs(result[7]) == pytest.approx(0.5, abs=1e-2)  # 90 deg / pi


def test_next_waypoint_lateral_sign_follows_vehicle_offset():
    lane = _StraightLane((0.0, 0.0), (60.0, 0.0))
    nav = _navigation([lane], ["A", "B"])
    # Vehicle is 2 m right of the lane centre, so the centreline waypoint lies
    # to its left (positive lateral in the ego frame).
    vehicle = _Vehicle((10.0, -2.0), 0.0, nav, lane=lane, lane_index=lane.index)
    result = _extract(vehicle)
    assert result[1] > 0.0
    assert result[8] == pytest.approx(1.0)

    left_vehicle = _Vehicle((10.0, 2.0), 0.0, nav, lane=lane, lane_index=lane.index)
    left_result = _extract(left_vehicle)
    assert left_result[1] < 0.0


def test_heading_error_and_curvature_signs_on_left_arc():
    lane = _ArcLane(radius=10.0, length=20.0)
    nav = _navigation([lane], ["A", "B"], total_length=20.0, completion=0.0)
    vehicle = _Vehicle((0.0, 0.0), 0.15, nav, lane=lane, lane_index=lane.index)

    result = _extract(vehicle, route_completion=0.0)

    # Vehicle heading is +0.15 rad relative to an initial east route tangent.
    assert result[4] == pytest.approx(0.15 / math.pi, abs=1e-2)
    # Left arc radius 10 m => signed curvature 0.1 / 0.2 = 0.5.
    assert result[5] == pytest.approx(0.5, abs=2e-2)
    assert result[10] == pytest.approx(1.0)


def test_missing_navigation_and_short_route_are_finite_and_flagged():
    vehicle = _Vehicle((0.0, 0.0), 0.0, None)
    result = _extract(vehicle)

    assert np.all(result[[8, 9, 10]] == 0.0)
    assert result[6] == pytest.approx(1.0)
    assert np.all(result[[0, 1, 2, 3, 4, 5, 7]] == 0.0)

    lane = _StraightLane((0.0, 0.0), (1.0, 0.0))
    nav = _navigation([lane], ["A", "B"], total_length=1.0, completion=0.0)
    short_vehicle = _Vehicle((0.0, 0.0), 0.0, nav, lane=lane, lane_index=lane.index)
    short = _extract(short_vehicle, route_completion=0.0)
    assert np.all(np.isfinite(short))
    assert short[10] == pytest.approx(1.0)
    assert short[8] == pytest.approx(1.0)


def test_extractor_validates_parameters():
    for kwargs in (
        {"scale_m": 0.0},
        {"scale_m": -1.0},
        {"next_waypoint_m": float("nan")},
        {"turn_horizon_m": 0.0},
        {"curvature_scale": 0.0},
        {"turn_threshold_rad": 0.2, "turn_onset_tolerance_rad": 0.3},
    ):
        with pytest.raises(ValueError):
            RoutePlannerExtractor(**kwargs)

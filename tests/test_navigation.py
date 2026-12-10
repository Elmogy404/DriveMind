"""Tests for local route-waypoint extraction."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from environments.navigation import NAVIGATION_SHAPE, WaypointExtractor


class _Lane:
    def __init__(self, point, width=4.0, length=10.0):
        self._point = np.asarray(point, dtype=np.float64)
        self.width = width
        self.length = length
        self.requested_laterals = []

    def position(self, _longitude, lateral):
        self.requested_laterals.append(float(lateral))
        # Positive lateral moves to the right of the lane centre.
        return self._point + np.array([0.0, -float(lateral)])


class _Vehicle:
    def __init__(self, position, navigation, lane_index=None):
        self.position = np.asarray(position, dtype=np.float64)
        self.navigation = navigation
        if lane_index is not None:
            self.lane_index = lane_index

    def convert_to_local_coordinates(self, delta, _z):
        # Translation-only fake: enough to check sign and scaling.
        return np.asarray(delta, dtype=np.float64)


def _navigation(points, checkpoints, lane_points=None):
    graph = {}
    for index, (start, end, point) in enumerate(zip(checkpoints, checkpoints[1:], points)):
        if lane_points is None:
            lanes = [point]
        else:
            lanes = lane_points[index]
        graph.setdefault(start, {})[end] = [_Lane(lane) for lane in lanes]
    return SimpleNamespace(
        checkpoints=list(checkpoints),
        current_road=SimpleNamespace(start_node=checkpoints[0], end_node=checkpoints[1]),
        map=SimpleNamespace(
            road_network=SimpleNamespace(graph=graph),
        ),
        get_checkpoints=lambda: (points[0], points[1]),
    )


def test_extracts_three_forward_waypoints_in_local_frame():
    points = [(20.0, 0.0), (30.0, 0.0), (40.0, 0.0)]
    nav = _navigation(points, ["A", "B", "C", "D"])
    vehicle = _Vehicle((10.0, 0.0), nav)

    waypoints = WaypointExtractor(scale_m=100.0).extract(vehicle)

    assert waypoints.shape == NAVIGATION_SHAPE
    assert waypoints.dtype == np.float32
    np.testing.assert_allclose(waypoints[:, 0], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(waypoints[:, 1], 0.0)
    np.testing.assert_allclose(waypoints[:, 2], 1.0)


def test_lateral_offset_has_consistent_sign():
    points = [(20.0, 4.0), (30.0, 4.0), (40.0, 4.0)]
    nav = _navigation(points, ["A", "B", "C", "D"])
    vehicle = _Vehicle((10.0, 0.0), nav)

    waypoints = WaypointExtractor(scale_m=100.0).extract(vehicle)

    np.testing.assert_allclose(waypoints[:, 1], 0.04, atol=1e-6)


def test_targets_ego_lane_centre_instead_of_road_centre():
    # Three lanes: lane 0 is 4 m left of the road centre, lane 1 is the centre.
    lane_points = [
        [(20.0, 8.0), (20.0, 4.0), (20.0, 0.0)],
        [(30.0, 8.0), (30.0, 4.0), (30.0, 0.0)],
        [(40.0, 8.0), (40.0, 4.0), (40.0, 0.0)],
    ]
    points = [(20.0, 4.0), (30.0, 4.0), (40.0, 4.0)]
    nav = _navigation(points, ["A", "B", "C", "D"], lane_points=lane_points)
    vehicle = _Vehicle((10.0, 4.0), nav, lane_index=("A", "B", 0))

    waypoints = WaypointExtractor(scale_m=100.0).extract(vehicle)

    # Lane 0's centre is 4 m left of the road centre, not the road centre itself.
    np.testing.assert_allclose(waypoints[:, 1], 0.04, atol=1e-6)
    requested = [
        lateral
        for segment in nav.map.road_network.graph.values()
        for lanes in segment.values()
        for lane_obj in lanes
        for lateral in lane_obj.requested_laterals
    ]
    assert requested and all(lateral == 0.0 for lateral in requested)


def test_clamps_lane_number_when_next_route_segment_has_fewer_lanes():
    lane_points = [
        [(20.0, 8.0), (20.0, 4.0), (20.0, 0.0)],
        [(30.0, 8.0), (30.0, 4.0)],
        [(40.0, 8.0), (40.0, 4.0)],
    ]
    points = [(20.0, 4.0), (30.0, 4.0), (40.0, 4.0)]
    nav = _navigation(points, ["A", "B", "C", "D"], lane_points=lane_points)
    vehicle = _Vehicle((10.0, 4.0), nav, lane_index=("A", "B", 2))

    waypoints = WaypointExtractor(scale_m=100.0).extract(vehicle)

    # Lane 2 exists on the first segment but is clamped to lane 1 afterwards.
    np.testing.assert_allclose(waypoints[0, 1], -0.04, atol=1e-6)
    np.testing.assert_allclose(waypoints[1:, 1], 0.0, atol=1e-6)


def test_missing_lane_number_uses_first_lane():
    lane_points = [
        [(20.0, 4.0), (20.0, 0.0)],
        [(30.0, 4.0), (30.0, 0.0)],
    ]
    points = [(20.0, 4.0), (30.0, 4.0)]
    nav = _navigation(points, ["A", "B", "C"], lane_points=lane_points)
    vehicle = _Vehicle((10.0, 4.0), nav)

    waypoints = WaypointExtractor(scale_m=100.0).extract(vehicle)

    np.testing.assert_allclose(waypoints[:, 1], 0.0, atol=1e-6)


def test_short_route_masks_missing_waypoints():
    points = [(20.0, 0.0)]
    nav = _navigation(points, ["A", "B"])
    vehicle = _Vehicle((10.0, 0.0), nav)

    waypoints = WaypointExtractor().extract(vehicle)

    assert waypoints[0, 2] == 1.0
    assert np.all(waypoints[1:] == 0.0)


def test_missing_navigation_returns_invalid_waypoints():
    vehicle = _Vehicle((0.0, 0.0), navigation=None)

    waypoints = WaypointExtractor().extract(vehicle)

    assert waypoints.shape == NAVIGATION_SHAPE
    assert np.all(waypoints == 0.0)


def test_scale_must_be_positive():
    for value in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scale_m"):
            WaypointExtractor(scale_m=value)

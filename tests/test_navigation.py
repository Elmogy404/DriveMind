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

    def position(self, _longitude, _lateral):
        return self._point.copy()


class _Vehicle:
    def __init__(self, position, navigation):
        self.position = np.asarray(position, dtype=np.float64)
        self.navigation = navigation

    def convert_to_local_coordinates(self, delta, _z):
        # Translation-only fake: enough to check sign and scaling.
        return np.asarray(delta, dtype=np.float64)


def _navigation(points, checkpoints):
    graph = {}
    for start, end, point in zip(checkpoints, checkpoints[1:], points):
        graph.setdefault(start, {})[end] = [_Lane(point)]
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

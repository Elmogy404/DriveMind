"""Unit tests for explicit lead-vehicle features (v8)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from environments.lead_vehicle_observation import (
    LEAD_VEHICLE_DIM,
    extract_lead_vehicle_features,
)


class _FakeVehicle:
    def __init__(self, position=(0.0, 0.0), velocity=(5.0, 0.0), heading=0.0):
        self.position = np.asarray(position, dtype=np.float64)
        self.velocity = np.asarray(velocity, dtype=np.float64)
        self.heading_theta = float(heading)
        self.speed = float(np.linalg.norm(self.velocity))

    def convert_to_local_coordinates(self, delta, _origin):
        delta = np.asarray(delta, dtype=np.float64).reshape(-1)[:2]
        c = math.cos(self.heading_theta)
        s = math.sin(self.heading_theta)
        return np.array(
            [c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]]
        )


class _Other:
    def __init__(self, position, velocity):
        self.position = np.asarray(position, dtype=np.float64)
        self.velocity = np.asarray(velocity, dtype=np.float64)


def test_no_lead_returns_clear_sentinels():
    ego = _FakeVehicle()
    result = extract_lead_vehicle_features(ego, None)
    assert result.shape == (LEAD_VEHICLE_DIM,)
    assert result.dtype == np.float32
    assert result[0] == 0.0
    assert result[1] == pytest.approx(1.0)
    assert result[3] == pytest.approx(1.0)


def test_detects_closest_in_lane_lead_and_closing_speed():
    ego = _FakeVehicle(position=(0.0, 0.0), velocity=(8.0, 0.0))
    lead_far = _Other((30.0, 0.2), (6.0, 0.0))
    lead_near = _Other((10.0, -0.5), (5.0, 0.0))
    side_car = _Other((5.0, 4.0), (8.0, 0.0))
    result = extract_lead_vehicle_features(
        ego, [lead_far, side_car, lead_near]
    )
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(10.0 / 50.0, abs=1e-5)
    assert result[2] == pytest.approx(3.0 / 20.0, abs=1e-5)
    assert result[3] == pytest.approx((10.0 / 3.0) / 5.0, abs=1e-5)
    assert result[4] == pytest.approx(-0.5 / 2.0, abs=1e-5)
    assert result[5] == pytest.approx(1.0)


def test_ignores_cars_behind_and_outside_lateral_range():
    ego = _FakeVehicle()
    behind = _Other((-10.0, 0.0), (5.0, 0.0))
    far_side = _Other((10.0, 12.0), (5.0, 0.0))
    result = extract_lead_vehicle_features(ego, [behind, far_side])
    assert result[0] == 0.0

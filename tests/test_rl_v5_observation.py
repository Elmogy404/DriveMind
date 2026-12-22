"""Tests for observation v5 (camera + 15 waypoints + GPS/IMU + lights)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from environments.rl_observation import (
    V5_GPS_IMU_DIM,
    V5_TRAFFIC_LIGHT_DIM,
    V5_WAYPOINT_SHAPE,
    RouteWaypointExtractor15,
    extract_traffic_light,
    extract_gps_imu,
)
from environments.rl_v5_env import RLV5Env

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


def test_route_waypoint_extractor_shape_and_missing_navigation():
    extractor = RouteWaypointExtractor15()
    assert extractor.shape == V5_WAYPOINT_SHAPE

    class EmptyVehicle:
        navigation = None

    result = extractor.extract(EmptyVehicle())
    assert result.shape == (15, 3)
    assert result.dtype == np.float32
    assert np.all(result == 0.0)


def test_gps_imu_and_traffic_light_defaults_are_finite():
    class Vehicle:
        speed = 6.0
        steering = 0.1
        heading_theta = 0.0
        last_current_action = [(0.0, 0.0), (0.1, 0.4)]
        navigation = None

    gps = extract_gps_imu(Vehicle(), route_completion=0.5)
    assert gps.shape == (V5_GPS_IMU_DIM,)
    assert gps.dtype == np.float32
    assert np.all(np.isfinite(gps))
    assert gps[-1] == 1.0

    class NoEngine:
        _env = None

    light = extract_traffic_light(NoEngine(), Vehicle())
    assert light.shape == (V5_TRAFFIC_LIGHT_DIM,)
    assert np.all(light == np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))


@requires_metadrive
def test_v5_environment_contract_and_reward_breakdown():
    env = RLV5Env(
        {
            "num_scenarios": 1,
            "start_seed": 4101,
            "horizon": 5,
            "map_region_size": 512,
        },
        reward_version="v3",
    )
    try:
        obs, _info = env.reset(seed=4101, options={"scenario_index": 0})
        assert set(obs) == {
            "image",
            "telemetry",
            "waypoints",
            "gps_imu",
            "traffic_light",
        }
        assert obs["image"].shape == (84, 84, 3, 1)
        assert obs["image"].dtype == np.uint8
        assert obs["waypoints"].shape == V5_WAYPOINT_SHAPE
        assert obs["waypoints"].shape == (15, 3)
        assert obs["gps_imu"].shape == (V5_GPS_IMU_DIM,)
        assert obs["traffic_light"].shape == (V5_TRAFFIC_LIGHT_DIM,)
        assert np.all(obs["waypoints"][:, 2] == 1.0)
        assert env.observation_space.contains(obs)

        next_obs, reward, terminated, truncated, info = env.step(
            np.zeros(2, dtype=np.float32)
        )
        assert env.observation_space.contains(next_obs)
        assert np.isfinite(reward)
        assert "reward_total" in info
        assert "reward_speed" in info
        assert "reward_lane" in info
    finally:
        env.close()

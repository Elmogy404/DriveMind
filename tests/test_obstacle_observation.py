"""Unit tests for lidar-derived obstacle features (v7)."""

from __future__ import annotations

import numpy as np
import pytest

from environments.obstacle_observation import (
    OBSTACLE_FEATURE_DIM,
    ObstacleFeatureExtractor,
)


def test_all_clear_cloud_defaults():
    extractor = ObstacleFeatureExtractor(num_lasers=12, distance_m=50.0, dt=0.1)
    result = extractor.extract(np.ones(12, dtype=np.float32), speed_mps=5.0)
    assert result.shape == (OBSTACLE_FEATURE_DIM,)
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))
    assert result[0] == pytest.approx(1.0)  # front
    assert result[4] == pytest.approx(1.0)  # all
    assert result[5] == pytest.approx(1.0)  # ttc clear
    assert result[6] == pytest.approx(0.0)  # no closing history
    assert result[8] == pytest.approx(1.0)  # valid


def test_front_obstacle_distance_ttc_and_bearing():
    extractor = ObstacleFeatureExtractor(num_lasers=12, distance_m=50.0, dt=0.1)
    cloud = np.ones(12, dtype=np.float32)
    cloud[0] = 0.2  # 10 m directly ahead
    result = extractor.extract(cloud, speed_mps=5.0)
    assert result[0] == pytest.approx(0.2)
    assert result[4] == pytest.approx(0.2)
    # 10 m / 5 m/s = 2 s, / 5 s horizon = 0.4
    assert result[5] == pytest.approx(0.4)
    assert result[7] == pytest.approx(0.0)  # straight ahead
    assert result[8] == pytest.approx(1.0)


def test_sector_clearances_and_left_positive_bearing():
    extractor = ObstacleFeatureExtractor(num_lasers=12, distance_m=50.0, dt=0.1)
    cloud = np.ones(12, dtype=np.float32)
    cloud[2] = 0.3  # 60 deg clockwise = front-right
    cloud[10] = 0.4  # -60 deg = front-left
    cloud[6] = 0.5  # 180 deg = rear
    result = extractor.extract(cloud, speed_mps=0.0)
    assert result[0] == pytest.approx(1.0)  # front clear
    assert result[1] == pytest.approx(0.4)  # front-left
    assert result[2] == pytest.approx(0.3)  # front-right
    assert result[3] == pytest.approx(0.5)  # rear
    # Nearest front ray is clear; bearing defaults to 0.
    assert result[7] == pytest.approx(0.0)

    cloud2 = np.ones(12, dtype=np.float32)
    cloud2[11] = 0.25  # obstacle near front-left at -30 deg
    result2 = extractor.extract(cloud2, speed_mps=0.0)
    # Left-positive bearing: -(-30 deg) / 90 deg = +1/3.
    assert result2[7] == pytest.approx(1.0 / 3.0, abs=1e-3)


def test_closing_speed_is_computed_from_previous_distance():
    extractor = ObstacleFeatureExtractor(num_lasers=8, distance_m=50.0, dt=0.1)
    first = np.ones(8, dtype=np.float32)
    first[0] = 0.80  # 40 m
    second = np.ones(8, dtype=np.float32)
    second[0] = 0.79  # 39.5 m -> closing 5 m/s
    extractor.extract(first, speed_mps=5.0)
    result = extractor.extract(second, speed_mps=5.0)
    assert result[6] == pytest.approx(5.0 / 20.0)
    extractor.reset()
    reset_result = extractor.extract(second, speed_mps=5.0)
    assert reset_result[6] == pytest.approx(0.0)


def test_invalid_cloud_reports_clear_but_invalid():
    extractor = ObstacleFeatureExtractor(num_lasers=8, distance_m=50.0, dt=0.1)
    result = extractor.extract(None, speed_mps=5.0)
    assert np.all(np.isfinite(result))
    assert result[0] == pytest.approx(1.0)
    assert result[8] == pytest.approx(0.0)

    bad = extractor.extract(np.ones(3, dtype=np.float32), speed_mps=5.0)
    assert bad[8] == pytest.approx(0.0)


def test_extractor_validates_arguments():
    for kwargs in (
        {"num_lasers": 4},
        {"distance_m": 0.0},
        {"dt": -0.1},
        {"ttc_horizon_s": 0.0},
        {"closing_speed_scale_mps": -1.0},
    ):
        with pytest.raises(ValueError):
            ObstacleFeatureExtractor(**kwargs)

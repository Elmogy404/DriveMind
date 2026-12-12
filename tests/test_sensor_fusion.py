"""Tests for the v3 sensor-fusion observation and feature extractor."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch
from gymnasium import spaces

from environments.lidar import LidarObservation
from vision.feature_extractor_v3 import DriveMindSensorFusionFeatureExtractor


def make_space(lidar_dim=60):
    return spaces.Dict(
        {
            "image": spaces.Box(
                low=0,
                high=255,
                shape=(84, 84, 3, 3),
                dtype=np.uint8,
            ),
            "telemetry": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(4,),
                dtype=np.float32,
            ),
            "navigation": spaces.Box(
                low=np.array([[-1.0, -1.0, 0.0]] * 3, dtype=np.float32),
                high=np.array([[1.0, 1.0, 1.0]] * 3, dtype=np.float32),
                dtype=np.float32,
            ),
            "lidar": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(lidar_dim,),
                dtype=np.float32,
            ),
        }
    )


class _FakeLidar:
    def __init__(self, value=0.25):
        self.value = value

    def perceive(self, vehicle, physics_world, num_lasers, distance):
        return [self.value] * num_lasers, set()


class _FakeVehicle:
    def __init__(self, value=0.25):
        self.lidar = _FakeLidar(value)


def test_lidar_observation_returns_normalized_vector():
    observation = LidarObservation(num_lasers=60, distance_m=50.0)

    result = observation.extract(_FakeVehicle(0.25), physics_world=object())

    assert result.shape == (60,)
    assert result.dtype == np.float32
    assert np.allclose(result, 0.25)


def test_lidar_observation_clips_and_falls_back_to_clear():
    observation = LidarObservation(num_lasers=8, distance_m=50.0)

    clipped = observation.extract(_FakeVehicle(1.5), physics_world=object())
    assert np.allclose(clipped, 1.0)

    clear = observation.extract(_FakeVehicle(), physics_world=None)
    assert np.allclose(clear, 1.0)


def test_sensor_fusion_feature_extractor_forward_and_backward():
    model = DriveMindSensorFusionFeatureExtractor(
        observation_space=make_space(),
        features_dim=256,
    )
    observations = {
        "image": torch.randint(0, 256, (4, 84, 84, 3, 3), dtype=torch.uint8),
        "telemetry": torch.rand(4, 4, dtype=torch.float32),
        "navigation": torch.rand(4, 3, 3, dtype=torch.float32),
        "lidar": torch.rand(4, 60, dtype=torch.float32),
    }

    features = model(observations)
    assert features.shape == (4, 256)
    assert torch.isfinite(features).all()

    features.mean().backward()
    assert model.cnn_encoder.cnn[0].weight.grad is not None
    assert model.lidar_encoder.network[0].weight.grad is not None
    assert model.fusion.fusion_network[0].weight.grad is not None


def test_sensor_fusion_feature_extractor_rejects_wrong_lidar_shape():
    space = make_space()
    space.spaces["lidar"] = spaces.Box(
        low=0.0,
        high=1.0,
        shape=(59,),
        dtype=np.float32,
    )
    with pytest.raises(ValueError, match="lidar shape"):
        DriveMindSensorFusionFeatureExtractor(observation_space=space)


requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


@requires_metadrive
def test_v3_environment_returns_lidar_and_waypoints():
    from environments import DriveMindEnv

    env = DriveMindEnv(
        {"num_scenarios": 1, "start_seed": 4101, "horizon": 2},
        navigation_observation=True,
        lidar_observation=True,
        reward_version="v2",
    )
    try:
        obs, _info = env.reset(options={"scenario_index": 0})

        assert set(obs) == {"image", "telemetry", "navigation", "lidar"}
        assert obs["lidar"].shape == (60,)
        assert obs["lidar"].dtype == np.float32
        assert np.all(np.isfinite(obs["lidar"]))
        assert obs["lidar"].min() >= 0.0
        assert obs["lidar"].max() <= 1.0
        assert env.observation_space.contains(obs)

        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)

        assert np.isfinite(reward)
        assert env.observation_space.contains(obs)
        assert obs["lidar"].shape == (60,)
        assert not (terminated and truncated)
    finally:
        env.close()

"""DriveMind v7 environment: v6 observations + lidar and obstacle features."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
from gymnasium import spaces

from .lidar import LidarObservation
from .obstacle_observation import OBSTACLE_FEATURE_DIM, ObstacleFeatureExtractor
from .rl_v6_env import RLV6Env
from .reward_v3 import RewardV3Config


class RLV7Env(RLV6Env):
    """MetaDrive wrapper adding lidar cloud and compact obstacle features."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        reward_v3_config: Optional[RewardV3Config] = None,
        waypoint_scale_m: float = 100.0,
        lidar_num_lasers: int = 60,
        lidar_distance_m: float = 50.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            config,
            reward_v3_config=reward_v3_config,
            waypoint_scale_m=waypoint_scale_m,
            lidar_num_lasers=lidar_num_lasers,
            lidar_distance_m=lidar_distance_m,
            **kwargs,
        )
        self._lidar = LidarObservation(
            int(self._lidar_num_lasers), float(self._lidar_distance_m)
        )
        self._obstacle = ObstacleFeatureExtractor(
            num_lasers=int(self._lidar_num_lasers),
            distance_m=float(self._lidar_distance_m),
            dt=self.dt,
        )
        self._cached_lidar_payload = None
        self._last_detected_objects = None
        base_space = self.observation_space
        spaces_dict = dict(base_space.spaces)
        spaces_dict["lidar"] = spaces.Box(
            low=0.0,
            high=1.0,
            shape=self._lidar.shape,
            dtype=np.float32,
        )
        spaces_dict["obstacle_features"] = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(OBSTACLE_FEATURE_DIM,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(spaces_dict)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        self._obstacle.reset()
        self._cached_lidar_payload = None
        self._last_detected_objects = None
        return super().reset(seed=seed, options=options)

    def _augment(
        self,
        base_obs: Mapping[str, np.ndarray],
        info: Mapping[str, Any],
    ) -> dict[str, np.ndarray]:
        obs = dict(super()._augment(base_obs, info))
        vehicle = self._get_vehicle()
        if self._cached_lidar_payload is not None:
            cloud, detected_objects = self._cached_lidar_payload
            self._cached_lidar_payload = None
        else:
            cloud, detected_objects = self._lidar.perceive_with_objects(
                vehicle, self._physics_world()
            )
        self._last_detected_objects = detected_objects
        if cloud is None:
            lidar_obs = np.ones(self._lidar.shape, dtype=np.float32)
        else:
            lidar_obs = cloud
        speed = float(np.asarray(obs["telemetry"], dtype=np.float32)[0])
        obs["lidar"] = lidar_obs
        obs["obstacle_features"] = self._obstacle.extract(cloud, speed)
        return obs

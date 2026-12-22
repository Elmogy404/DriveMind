"""DriveMind v5 environment wrapper for pure-RL camera + sensor driving."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
from gymnasium import spaces

from .expert_observation import EXPERT_OBSERVATION_DIM  # noqa: F401  (kept import-light)
from .metadrive_env import DriveMindEnv
from .reward_v3 import RewardV3Config
from .rl_observation import (
    RouteWaypointExtractor15,
    V5_GPS_IMU_DIM,
    V5_TRAFFIC_LIGHT_DIM,
    V5_WAYPOINT_SHAPE,
    extract_gps_imu,
    extract_traffic_light,
)


class RLV5Env(DriveMindEnv):
    """MetaDrive wrapper with front camera + route waypoints + GPS/IMU/light."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        reward_v3_config: Optional[RewardV3Config] = None,
        waypoint_scale_m: float = 100.0,
        **kwargs: Any,
    ) -> None:
        overrides: dict[str, Any] = dict(config or {})
        # v5 uses a single front-camera frame encoded by the VAE.
        overrides["stack_size"] = 1
        kwargs.pop("navigation_observation", None)
        super().__init__(
            overrides,
            reward_version=kwargs.pop("reward_version", "v3"),
            reward_v3_config=reward_v3_config,
            navigation_observation=True,
            waypoint_scale_m=waypoint_scale_m,
            **kwargs,
        )
        self._v5_waypoints = RouteWaypointExtractor15(scale_m=float(waypoint_scale_m))
        base_space = self.observation_space
        self.observation_space = spaces.Dict(
            {
                "image": base_space.spaces["image"],
                "telemetry": base_space.spaces["telemetry"],
                "waypoints": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=V5_WAYPOINT_SHAPE,
                    dtype=np.float32,
                ),
                "gps_imu": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(V5_GPS_IMU_DIM,),
                    dtype=np.float32,
                ),
                "traffic_light": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(V5_TRAFFIC_LIGHT_DIM,),
                    dtype=np.float32,
                ),
            }
        )

    def _augment(
        self,
        base_obs: Mapping[str, np.ndarray],
        info: Mapping[str, Any],
    ) -> dict[str, np.ndarray]:
        vehicle = self._get_vehicle()
        telemetry = np.asarray(base_obs["telemetry"], dtype=np.float32)
        return {
            "image": np.asarray(base_obs["image"], dtype=np.uint8),
            "telemetry": telemetry,
            "waypoints": self._v5_waypoints.extract(vehicle),
            "gps_imu": extract_gps_imu(
                vehicle,
                route_completion=(
                    float(info.get("route_completion"))
                    if info.get("route_completion") is not None
                    else None
                ),
                dt=self.dt,
                yaw_rate=float(telemetry[2]),
                acceleration=float(telemetry[3]),
            ),
            "traffic_light": extract_traffic_light(self, vehicle),
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        return self._augment(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return self._augment(obs, info), reward, terminated, truncated, info

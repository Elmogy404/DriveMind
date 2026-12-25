"""DriveMind v8 environment: v7 + explicit lead-vehicle features."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
from gymnasium import spaces

from .lead_vehicle_observation import (
    DEFAULT_LEAD_MAX_DISTANCE_M,
    DEFAULT_LEAD_CLOSING_SCALE_MPS,
    LEAD_VEHICLE_DIM,
    extract_lead_vehicle_features,
)
from .rl_v7_env import RLV7Env
from .reward_v3 import RewardV3Config


class RLV8Env(RLV7Env):
    """MetaDrive wrapper adding explicit lead-vehicle distance/speed/TTC features."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        reward_v3_config: Optional[RewardV3Config] = None,
        waypoint_scale_m: float = 100.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            config,
            reward_v3_config=reward_v3_config,
            waypoint_scale_m=waypoint_scale_m,
            **kwargs,
        )
        spaces_dict = dict(self.observation_space.spaces)
        spaces_dict["lead_vehicle"] = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(LEAD_VEHICLE_DIM,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(spaces_dict)

    def _lead_features(self, vehicle: Any) -> np.ndarray:
        return extract_lead_vehicle_features(
            vehicle,
            getattr(self, "_last_detected_objects", None),
        )

    def _reward_auxiliary(self, vehicle: Any) -> Mapping[str, Any]:
        cloud, detected_objects = self._lidar.perceive_with_objects(
            vehicle, self._physics_world()
        )
        self._cached_lidar_payload = (cloud, detected_objects)
        self._last_detected_objects = detected_objects
        lead = extract_lead_vehicle_features(vehicle, detected_objects)
        if lead[0] < 0.5:
            return {"lead_gap_m": None, "lead_closing_speed_mps": 0.0}
        gap_m = float(lead[1]) * DEFAULT_LEAD_MAX_DISTANCE_M
        closing_mps = float(lead[2]) * DEFAULT_LEAD_CLOSING_SCALE_MPS
        return {
            "lead_gap_m": gap_m,
            "lead_closing_speed_mps": closing_mps,
        }

    def _augment(
        self,
        base_obs: Mapping[str, np.ndarray],
        info: Mapping[str, Any],
    ) -> dict[str, np.ndarray]:
        obs = dict(super()._augment(base_obs, info))
        vehicle = self._get_vehicle()
        obs["lead_vehicle"] = self._lead_features(vehicle)
        return obs

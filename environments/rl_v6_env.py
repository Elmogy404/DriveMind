"""DriveMind v6 environment wrapper: v5 observations + navigation planner."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
from gymnasium import spaces

from .navigation_planner import NAV_PLANNER_DIM, RoutePlannerExtractor
from .rl_v5_env import RLV5Env
from .reward_v3 import RewardV3Config


class RLV6Env(RLV5Env):
    """MetaDrive wrapper adding route-aware planner features to v5."""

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
        self._navigation_planner = RoutePlannerExtractor(
            scale_m=float(waypoint_scale_m)
        )
        base_space = self.observation_space
        spaces_dict = dict(base_space.spaces)
        spaces_dict["navigation_planner"] = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(NAV_PLANNER_DIM,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(spaces_dict)

    def _augment(
        self,
        base_obs: Mapping[str, np.ndarray],
        info: Mapping[str, Any],
    ) -> dict[str, np.ndarray]:
        obs = dict(super()._augment(base_obs, info))
        route_completion_raw = info.get("route_completion")
        route_completion: Optional[float] = None
        if route_completion_raw is not None:
            try:
                route_completion = float(route_completion_raw)
            except (TypeError, ValueError):
                route_completion = None
        obs["navigation_planner"] = self._navigation_planner.extract(
            self._get_vehicle(),
            route_completion=route_completion,
        )
        return obs

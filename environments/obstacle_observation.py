"""Compact obstacle/proximity features derived from the MetaDrive lidar cloud.

The full lidar vector is exposed separately as observation key ``lidar``.
This extractor distills it into sector clearances, a simple front TTC proxy,
closing speed, and the bearing of the nearest front obstacle.  Lidar lasers
point forward at index 0 and increase clockwise; sector bearings are converted
back to a left-positive ego-frame convention for the obstacle vector.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

DEFAULT_TTC_HORIZON_S = 5.0
DEFAULT_CLOSING_SPEED_SCALE_MPS = 20.0

OBSTACLE_FEATURE_NAMES: tuple[str, ...] = (
    "front_clearance",
    "front_left_clearance",
    "front_right_clearance",
    "rear_clearance",
    "all_clearance",
    "front_ttc",
    "front_closing_speed",
    "front_nearest_bearing",
    "lidar_valid",
)
OBSTACLE_FEATURE_DIM = len(OBSTACLE_FEATURE_NAMES)


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


class ObstacleFeatureExtractor:
    """Build compact obstacle features from normalized lidar hit fractions."""

    def __init__(
        self,
        *,
        num_lasers: int = 60,
        distance_m: float = 50.0,
        dt: float = 0.1,
        ttc_horizon_s: float = DEFAULT_TTC_HORIZON_S,
        closing_speed_scale_mps: float = DEFAULT_CLOSING_SPEED_SCALE_MPS,
    ) -> None:
        if isinstance(num_lasers, bool) or not isinstance(num_lasers, int) or num_lasers < 8:
            raise ValueError(f"num_lasers must be an integer >= 8, got {num_lasers!r}")
        for name, value in (
            ("distance_m", distance_m),
            ("dt", dt),
            ("ttc_horizon_s", ttc_horizon_s),
            ("closing_speed_scale_mps", closing_speed_scale_mps),
        ):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}") from exc
            if not math.isfinite(number) or number <= 0.0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")
        self.num_lasers = int(num_lasers)
        self.distance_m = float(distance_m)
        self.dt = float(dt)
        self.ttc_horizon_s = float(ttc_horizon_s)
        self.closing_speed_scale_mps = float(closing_speed_scale_mps)
        self._prev_front_distance_m: Optional[float] = None

    @property
    def shape(self) -> tuple[int]:
        return (OBSTACLE_FEATURE_DIM,)

    def reset(self) -> None:
        self._prev_front_distance_m = None

    def _vehicle_bearing_rad(self, index: int) -> float:
        theta = 2.0 * math.pi * float(index) / float(self.num_lasers)
        return theta - 2.0 * math.pi if theta > math.pi else theta

    def extract(
        self,
        lidar_fractions: Optional[Any],
        speed_mps: float = 0.0,
    ) -> np.ndarray:
        output = np.zeros(self.shape, dtype=np.float32)
        # Clear-by-default values; validity flag stays zero until a valid cloud
        # is supplied.
        output[0:5] = 1.0
        output[5] = 1.0
        if lidar_fractions is None:
            return output
        try:
            fractions = np.asarray(lidar_fractions, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return output
        if fractions.size != self.num_lasers or not np.all(np.isfinite(fractions)):
            return output
        fractions = np.clip(fractions, 0.0, 1.0)

        front_mask = []
        front_left_mask = []
        front_right_mask = []
        rear_mask = []
        for index in range(self.num_lasers):
            bearing = self._vehicle_bearing_rad(index)
            if abs(bearing) <= math.pi / 6.0 + 1e-9:
                front_mask.append(index)
            elif bearing > 0.0 and bearing <= math.pi / 2.0 + 1e-9:
                front_right_mask.append(index)
            elif bearing < 0.0 and bearing >= -math.pi / 2.0 - 1e-9:
                front_left_mask.append(index)
            else:
                rear_mask.append(index)

        def clearance(mask: list[int]) -> float:
            if not mask:
                return 1.0
            return float(np.min(fractions[mask]))

        front = clearance(front_mask)
        front_left = clearance(front_left_mask)
        front_right = clearance(front_right_mask)
        rear = clearance(rear_mask)
        all_clearance = float(np.min(fractions))

        output[0] = _clip(front, 0.0, 1.0)
        output[1] = _clip(front_left, 0.0, 1.0)
        output[2] = _clip(front_right, 0.0, 1.0)
        output[3] = _clip(rear, 0.0, 1.0)
        output[4] = _clip(all_clearance, 0.0, 1.0)

        front_distance_m = front * self.distance_m
        speed = abs(float(speed_mps)) if math.isfinite(float(speed_mps)) else 0.0
        ttc_s = front_distance_m / max(speed, 0.1)
        output[5] = _clip(ttc_s / self.ttc_horizon_s, 0.0, 1.0)

        closing = 0.0
        if self._prev_front_distance_m is not None:
            closing = (self._prev_front_distance_m - front_distance_m) / self.dt
        self._prev_front_distance_m = front_distance_m
        output[6] = _clip(closing / self.closing_speed_scale_mps)

        bearing_norm = 0.0
        if front_mask:
            closest_index = min(front_mask, key=lambda idx: float(fractions[idx]))
            if float(fractions[closest_index]) < 1.0:
                # Lidar index increases clockwise (right positive); invert so
                # positive bearing means obstacle to the left, matching the
                # rest of the ego-frame observations.
                bearing = self._vehicle_bearing_rad(closest_index)
                bearing_norm = _clip(-bearing / (math.pi / 2.0))
        output[7] = bearing_norm
        output[8] = 1.0
        return output

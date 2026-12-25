"""Lidar observation used by the opt-in sensor-fusion (v3) contract.

MetaDrive's lidar returns a 360-degree array of hit fractions: ``0`` means an
object is at the sensor and ``1`` means no object within the configured range.
Laser index 0 points forward and indices increase clockwise.

The sensor is queried directly instead of adding a second lidar sensor, so the
existing MetaDrive lidar configuration remains the single source of truth.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

DEFAULT_LIDAR_NUM_LASERS = 60
DEFAULT_LIDAR_DISTANCE_M = 50.0
LIDAR_DIM = DEFAULT_LIDAR_NUM_LASERS
LIDAR_SHAPE = (LIDAR_DIM,)


class LidarObservation:
    """Build a fixed-size normalized lidar vector for one ego vehicle."""

    def __init__(
        self,
        num_lasers: int = DEFAULT_LIDAR_NUM_LASERS,
        distance_m: float = DEFAULT_LIDAR_DISTANCE_M,
    ) -> None:
        if isinstance(num_lasers, bool) or not isinstance(num_lasers, int):
            raise ValueError(f"num_lasers must be an integer, got {num_lasers!r}")
        if num_lasers < 8:
            raise ValueError(f"num_lasers must be >= 8, got {num_lasers}")
        try:
            distance = float(distance_m)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"distance_m must be a finite positive number, got {distance_m!r}"
            ) from exc
        if not math.isfinite(distance) or distance <= 0.0:
            raise ValueError(
                f"distance_m must be a finite positive number, got {distance_m!r}"
            )
        self.num_lasers = int(num_lasers)
        self.distance_m = distance

    @property
    def shape(self) -> tuple[int]:
        return (self.num_lasers,)

    @property
    def observation_space(self):
        from gymnasium import spaces

        return spaces.Box(
            low=0.0,
            high=1.0,
            shape=self.shape,
            dtype=np.float32,
        )

    def perceive_with_objects(
        self,
        vehicle: Any,
        physics_world: Optional[Any] = None,
    ) -> tuple[Optional[np.ndarray], Any]:
        """Return ``(cloud, detected_objects)`` or ``(None, None)`` if unavailable."""
        if physics_world is None:
            return None, None
        try:
            lidar = getattr(vehicle, "lidar", None)
            if lidar is None:
                return None, None
            # MetaDrive exposes both a dynamic-world wrapper and a raw physics
            # world depending on the call site.  Prefer the dynamic world.
            world = getattr(physics_world, "dynamic_world", physics_world)
            cloud, detected_objects = lidar.perceive(
                vehicle,
                world,
                num_lasers=self.num_lasers,
                distance=self.distance_m,
            )
            points = np.asarray(cloud, dtype=np.float32).reshape(-1)
            if points.size != self.num_lasers:
                return None, None
            points = np.nan_to_num(points, nan=1.0, posinf=1.0, neginf=0.0)
            return np.clip(points, 0.0, 1.0).astype(np.float32, copy=False), detected_objects
        except (AttributeError, IndexError, TypeError, ValueError):
            return None, None

    def perceive(
        self,
        vehicle: Any,
        physics_world: Optional[Any] = None,
    ) -> Optional[np.ndarray]:
        """Return the normalized ``(num_lasers,)`` cloud, or ``None`` if unavailable."""
        points, _ = self.perceive_with_objects(vehicle, physics_world)
        return points

    def extract(
        self,
        vehicle: Any,
        physics_world: Optional[Any] = None,
    ) -> np.ndarray:
        """Return ``(num_lasers,)`` hit fractions in ``[0, 1]``.

        A missing or temporarily unavailable sensor produces an all-clear
        vector.  Losing lidar must not make the observation contract fail, and
        the camera branch can still drive the vehicle.
        """
        points = self.perceive(vehicle, physics_world)
        if points is None:
            return np.ones(self.shape, dtype=np.float32)
        return points

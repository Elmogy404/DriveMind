"""Observation construction and validation for DriveMind.

Observation v1 (default, backward compatible):

    {
        "image":     uint8, shape (height, width, 3, stack_size), values [0, 255]
        "telemetry": float32, shape (6,)
    }

Observation v2 (opt-in, used by the navigation feature extractor):

    {
        "image":       uint8, shape (height, width, 3, stack_size), values [0, 255]
        "telemetry":   float32, shape (4,)
        "navigation":  float32, shape (3, 3): [forward, lateral, valid] x 3
    }

Observation v3 (opt-in, sensor fusion):

    {
        "image":       uint8, shape (height, width, 3, stack_size), values [0, 255]
        "telemetry":   float32, shape (4,)
        "navigation":  float32, shape (3, 3): [forward, lateral, valid] x 3
        "lidar":       float32, shape (lidar_num_lasers,), values [0, 1]
    }
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from gymnasium import spaces

from .lidar import (
    DEFAULT_LIDAR_DISTANCE_M,
    DEFAULT_LIDAR_NUM_LASERS,
    LidarObservation,
)
from .navigation import (
    DEFAULT_WAYPOINT_SCALE_M,
    NAVIGATION_SHAPE,
    WaypointExtractor,
)
from .telemetry import (
    TELEMETRY_DIM,
    TELEMETRY_DIM_NO_NAV,
    TelemetryExtractor,
)

IMAGE_KEY = "image"
TELEMETRY_KEY = "telemetry"
NAVIGATION_KEY = "navigation"
LIDAR_KEY = "lidar"
RGB_CHANNELS = 3


class ObservationError(ValueError):
    """Raised when a raw or final observation violates the contract."""


def image_shape_from_config(
    config: Mapping[str, Any]
) -> tuple[int, int, int, int]:

    try:
        source = config["vehicle_config"]["image_source"]
        sensor = config["sensors"][source]

        width = int(sensor[1])
        height = int(sensor[2])
        stack = int(config["stack_size"])

    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(
            "Config must define vehicle_config.image_source, "
            "a matching sensors entry and stack_size."
        ) from exc

    if min(width, height, stack) < 1:
        raise ValueError(
            f"Invalid image config: width={width}, "
            f"height={height}, stack_size={stack}"
        )

    return (height, width, RGB_CHANNELS, stack)


def build_observation_space(
    image_shape: tuple[int, int, int, int],
    *,
    navigation_observation: bool = False,
    lidar_observation: bool = False,
    lidar_shape: tuple[int, ...] = (DEFAULT_LIDAR_NUM_LASERS,),
) -> spaces.Dict:
    if not isinstance(navigation_observation, bool):
        raise ValueError(
            "navigation_observation must be a bool, got "
            f"{navigation_observation!r}"
        )
    if not isinstance(lidar_observation, bool):
        raise ValueError(
            f"lidar_observation must be a bool, got {lidar_observation!r}"
        )
    if lidar_observation and not navigation_observation:
        raise ValueError("lidar_observation requires navigation_observation")
    if lidar_observation and (
        not isinstance(lidar_shape, tuple) or len(lidar_shape) != 1
    ):
        raise ValueError(
            f"lidar_shape must be a 1-D tuple, got {lidar_shape!r}"
        )

    inf = np.inf

    low = np.array(
        [-inf, -1.0, -inf, -1.0, -1.0, -inf],
        dtype=np.float32
    )

    high = np.array(
        [inf, 1.0, inf, 1.0, 1.0, inf],
        dtype=np.float32
    )

    if navigation_observation:
        telemetry_space = spaces.Box(
            low=low[[0, 1, 2, 5]],
            high=high[[0, 1, 2, 5]],
            dtype=np.float32,
        )
        nav_space = spaces.Box(
            low=np.array(
                [[-1.0, -1.0, 0.0]] * NAVIGATION_SHAPE[0],
                dtype=np.float32,
            ),
            high=np.array(
                [[1.0, 1.0, 1.0]] * NAVIGATION_SHAPE[0],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        observation_spaces = {
            IMAGE_KEY: spaces.Box(
                low=0,
                high=255,
                shape=image_shape,
                dtype=np.uint8
            ),
            TELEMETRY_KEY: telemetry_space,
            NAVIGATION_KEY: nav_space,
        }
        if lidar_observation:
            observation_spaces[LIDAR_KEY] = spaces.Box(
                low=0.0,
                high=1.0,
                shape=lidar_shape,
                dtype=np.float32,
            )
        return spaces.Dict(observation_spaces)

    return spaces.Dict(
        {
            IMAGE_KEY: spaces.Box(
                low=0,
                high=255,
                shape=image_shape,
                dtype=np.uint8
            ),

            TELEMETRY_KEY: spaces.Box(
                low,
                high,
                dtype=np.float32
            ),
        }
    )


class ObservationBuilder:
    """Build the observation dictionary for one DriveMind episode."""

    def __init__(
        self,
        image_shape: tuple[int, int, int, int],
        dt: float,
        *,
        navigation_observation: bool = False,
        lidar_observation: bool = False,
        lidar_num_lasers: int = DEFAULT_LIDAR_NUM_LASERS,
        lidar_distance_m: float = DEFAULT_LIDAR_DISTANCE_M,
        waypoint_scale_m: float = DEFAULT_WAYPOINT_SCALE_M,
    ) -> None:
        if not isinstance(navigation_observation, bool):
            raise ValueError(
                "navigation_observation must be a bool, got "
                f"{navigation_observation!r}"
            )
        if not isinstance(lidar_observation, bool):
            raise ValueError(
                f"lidar_observation must be a bool, got {lidar_observation!r}"
            )
        if lidar_observation and not navigation_observation:
            raise ValueError("lidar_observation requires navigation_observation")
        self.image_shape = tuple(image_shape)
        self.navigation_observation = navigation_observation
        self.lidar_observation = lidar_observation

        self._lidar = (
            LidarObservation(lidar_num_lasers, lidar_distance_m)
            if lidar_observation
            else None
        )
        self.observation_space = build_observation_space(
            self.image_shape,
            navigation_observation=navigation_observation,
            lidar_observation=lidar_observation,
            lidar_shape=(
                self._lidar.shape
                if self._lidar is not None
                else (DEFAULT_LIDAR_NUM_LASERS,)
            ),
        )

        self._telemetry = TelemetryExtractor(
            dt,
            include_navigation_checkpoint=not navigation_observation,
        )
        self._waypoints = (
            WaypointExtractor(waypoint_scale_m)
            if navigation_observation
            else None
        )

    @property
    def dt(self) -> float:
        return self._telemetry.dt

    @property
    def telemetry(self) -> TelemetryExtractor:
        return self._telemetry

    @property
    def telemetry_dim(self) -> int:
        return TELEMETRY_DIM_NO_NAV if self.navigation_observation else TELEMETRY_DIM

    @property
    def lidar_dim(self) -> int:
        return 0 if self._lidar is None else self._lidar.num_lasers

    def reset(
        self,
        raw_obs: Any,
        vehicle: Any,
        physics_world: Any = None,
    ) -> dict[str, np.ndarray]:

        telemetry = self._telemetry.reset(vehicle)

        return self._compose(raw_obs, telemetry, vehicle, physics_world)

    def step(
        self,
        raw_obs: Any,
        vehicle: Any,
        commanded_action: Any = None,
        physics_world: Any = None,
    ) -> dict[str, np.ndarray]:

        # ``commanded_action`` is kept for API compatibility with the wrapper.
        del commanded_action
        telemetry = self._telemetry.update(vehicle)

        return self._compose(raw_obs, telemetry, vehicle, physics_world)

    def _extract_image(self, raw_obs: Any) -> np.ndarray:

        if not isinstance(raw_obs, Mapping) or IMAGE_KEY not in raw_obs:
            raise ObservationError(
                f"Raw MetaDrive observation must contain '{IMAGE_KEY}'."
            )

        image = raw_obs[IMAGE_KEY]

        if not isinstance(image, np.ndarray):
            raise ObservationError(
                f"Raw image must be numpy array, got {type(image).__name__}."
            )

        if image.dtype not in (np.uint8, np.float32):
            raise ObservationError(
                f"Raw image dtype must be uint8 or float32, got {image.dtype}. "
                "Check MetaDrive norm_pixel=False."
            )

        if image.shape != self.image_shape:
            raise ObservationError(
                f"Raw image shape {image.shape} != expected {self.image_shape}."
            )

        if image.dtype == np.float32:
            if not np.all(np.isfinite(image)):
                raise ObservationError(
                    "Raw image contains NaN or infinity."
                )

            lo = float(image.min())
            hi = float(image.max())

            if lo < 0.0 or hi > 255.0:
                raise ObservationError(
                    f"Float32 image values must be in [0, 255], "
                    f"got [{lo}, {hi}]. MetaDrive norm_pixel must be False."
                )

            # MetaDrive 0.4.3's ImageObservation.reset() allocates the frame
            # stack as float32 even when norm_pixel=False (see image_obs.py).
            # Convert it back to the DriveMind uint8 contract here.

        # Copy because MetaDrive may reuse its frame-stack buffer.
        return np.array(image, dtype=np.uint8, copy=True)

    def _compose(
        self,
        raw_obs: Any,
        telemetry: np.ndarray,
        vehicle: Any,
        physics_world: Any = None,
    ) -> dict[str, np.ndarray]:

        obs = {
            IMAGE_KEY: self._extract_image(raw_obs),
            TELEMETRY_KEY: telemetry
        }

        if self._waypoints is not None:
            obs[NAVIGATION_KEY] = self._waypoints.extract(vehicle)

        if self._lidar is not None:
            obs[LIDAR_KEY] = self._lidar.extract(vehicle, physics_world)

        if not self.observation_space.contains(obs):
            raise ObservationError(
                self._explain_violation(obs)
            )

        return obs

    def _explain_violation(
        self,
        obs: Mapping[str, np.ndarray]
    ) -> str:

        bad = [
            key
            for key, space in self.observation_space.spaces.items()
            if not space.contains(obs[key])
        ]

        details = ", ".join(
            f"{key}: shape={obs[key].shape}, dtype={obs[key].dtype}"
            for key in bad
        )

        extra = ""

        if TELEMETRY_KEY in bad:
            extra = (
                f" telemetry={obs[TELEMETRY_KEY].tolist()} "
                "(expected shape and range declared by observation_space)."
            )

        return (
            f"Observation violates observation_space: "
            f"{details}.{extra}"
        )

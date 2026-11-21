"""Observation construction and validation for DriveMind.

Final observation contract (exactly two keys):

    {
        "image":     float32, shape (height, width, 3, stack_size), values in [0, 1]
        "telemetry": float32, shape (6,)   # see environment.telemetry
    }

The image layout is NOT transposed; the CNN feature extractor handles that.
MetaDrive's own 19-dim "state" vector is never read or forwarded.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
from gymnasium import spaces

from .telemetry import TELEMETRY_DIM, TelemetryExtractor

IMAGE_KEY = "image"
TELEMETRY_KEY = "telemetry"
RGB_CHANNELS = 3


class ObservationError(ValueError):
    """Raised when a raw or final observation violates the contract."""


def image_shape_from_config(config: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Expected image shape (height, width, channels, stack_size) from a MetaDrive config.

    MetaDrive sensor entries are (SensorClass, width, height); the observation
    array is (height, width, channels, stack_size).
    """
    try:
        source = config["vehicle_config"]["image_source"]
        sensor = config["sensors"][source]
        width, height = int(sensor[1]), int(sensor[2])
        stack = int(config["stack_size"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(
            "Config must define vehicle_config.image_source, a matching sensors entry "
            "(SensorClass, width, height), and stack_size."
        ) from exc
    if min(width, height, stack) < 1:
        raise ValueError(f"Invalid image config: width={width}, height={height}, stack_size={stack}")
    return (height, width, RGB_CHANNELS, stack)


def build_observation_space(image_shape: tuple[int, int, int, int]) -> spaces.Dict:
    """Gymnasium Dict space for the final observation.

    Speed, yaw rate and acceleration have no defensible finite bounds, so they
    are unbounded; steering and previous actions are normalized to [-1, 1].
    """
    inf = np.inf
    low = np.array([-inf, -1.0, -inf, -1.0, -1.0, -inf], dtype=np.float32)
    high = np.array([inf, 1.0, inf, 1.0, 1.0, inf], dtype=np.float32)
    return spaces.Dict(
        {
            IMAGE_KEY: spaces.Box(0.0, 1.0, shape=image_shape, dtype=np.float32),
            TELEMETRY_KEY: spaces.Box(low, high, dtype=np.float32),
        }
    )


class ObservationBuilder:
    """Turns (raw MetaDrive obs, ego vehicle) into the DriveMind observation."""

    def __init__(self, image_shape: tuple[int, int, int, int], dt: float) -> None:
        self.image_shape = tuple(image_shape)
        self.observation_space = build_observation_space(self.image_shape)
        self._telemetry = TelemetryExtractor(dt)

    @property
    def dt(self) -> float:
        return self._telemetry.dt

    @property
    def telemetry(self) -> TelemetryExtractor:
        return self._telemetry

    def reset(self, raw_obs: Any, vehicle: Any) -> dict[str, np.ndarray]:
        telemetry = self._telemetry.reset(vehicle)
        return self._compose(raw_obs, telemetry)

    def step(self, raw_obs: Any, vehicle: Any, commanded_action: Any = None) -> dict[str, np.ndarray]:
        telemetry = self._telemetry.update(vehicle, commanded_action)
        return self._compose(raw_obs, telemetry)

    # ------------------------------------------------------------------ helpers
    def _extract_image(self, raw_obs: Any) -> np.ndarray:
        if not isinstance(raw_obs, Mapping) or IMAGE_KEY not in raw_obs:
            raise ObservationError(f"Raw MetaDrive observation must be a mapping with an '{IMAGE_KEY}' entry.")
        image = raw_obs[IMAGE_KEY]
        if not isinstance(image, np.ndarray):
            raise ObservationError(
                f"Raw image must be a numpy array, got {type(image).__name__} "
                "(is 'image_on_cuda' accidentally enabled?)."
            )
        if image.dtype != np.float32:
            raise ObservationError(f"Raw image dtype must be float32, got {image.dtype} (is 'norm_pixel' True?).")
        if image.shape != self.image_shape:
            raise ObservationError(f"Raw image shape {image.shape} != expected {self.image_shape}.")
        if not np.all(np.isfinite(image)):
            raise ObservationError("Raw image contains NaN or infinity.")
        lo, hi = float(image.min()), float(image.max())
        if lo < 0.0 or hi > 1.0:
            raise ObservationError(f"Raw image values must lie in [0, 1], got range [{lo}, {hi}].")
        # MetaDrive may reuse its frame-stack buffer between steps -> always copy.
        return np.array(image, dtype=np.float32, copy=True)

    def _compose(self, raw_obs: Any, telemetry: np.ndarray) -> dict[str, np.ndarray]:
        obs = {IMAGE_KEY: self._extract_image(raw_obs), TELEMETRY_KEY: telemetry}
        if not self.observation_space.contains(obs):
            raise ObservationError(self._explain_violation(obs))
        return obs

    def _explain_violation(self, obs: Mapping[str, np.ndarray]) -> str:
        bad = [k for k, space in self.observation_space.spaces.items() if not space.contains(obs[k])]
        details = ", ".join(f"{k}: shape={obs[k].shape}, dtype={obs[k].dtype}" for k in bad)
        extra = ""
        if TELEMETRY_KEY in bad:
            extra = f" telemetry={obs[TELEMETRY_KEY].tolist()} (steering/previous actions must be in [-1, 1])."
        return f"Observation violates observation_space for: {details}.{extra}"

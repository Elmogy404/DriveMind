"""Vehicle telemetry extraction for DriveMind.

The policy receives exactly six telemetry values, always in this order:

    index  name                          source                         unit
    -----  ----------------------------  -----------------------------  -----------
    0      speed_mps                     vehicle.speed                  m/s
    1      steering                      vehicle.steering               normalized
    2      yaw_rate_radps                wrapped d(heading_theta) / dt  rad/s
    3      prev_steering_action          latest applied action[0]       normalized
    4      prev_throttle_brake_action    latest applied action[1]       normalized
    5      acceleration_mps2             d(speed) / dt                  m/s^2

Nothing here reads road, lane, border, or navigation information.
Physical values are never clipped or normalized; invalid (NaN/inf/missing)
measurements raise ``TelemetryError`` instead of being silently repaired.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

TELEMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "speed_mps",
    "steering",
    "yaw_rate_radps",
    "prev_steering_action",
    "prev_throttle_brake_action",
    "acceleration_mps2",
)
TELEMETRY_DIM: int = len(TELEMETRY_FEATURE_NAMES)

# MetaDrive 0.4.3 defaults, used ONLY if the active config lacks the keys.
_DEFAULT_PHYSICS_WORLD_STEP_SIZE = 0.02
_DEFAULT_DECISION_REPEAT = 5


class TelemetryError(ValueError):
    """Raised when a vehicle measurement is missing, non-finite, or malformed."""


def _lookup(config: Any, key: str) -> Any:
    """Return config[key], or None if config is None / lacks the key."""
    if config is None:
        return None
    try:
        return config[key]
    except (KeyError, TypeError, IndexError, AttributeError):
        return None


def dt_from_config(*configs: Any) -> float:
    """Agent decision interval: physics_world_step_size * decision_repeat.

    Each config (dict-like) is searched in order for each key. Missing keys fall
    back to MetaDrive's documented defaults (0.02 and 5 -> dt = 0.1 s).
    """
    step = None
    repeat = None
    for cfg in configs:
        if step is None:
            step = _lookup(cfg, "physics_world_step_size")
        if repeat is None:
            repeat = _lookup(cfg, "decision_repeat")
    if step is None:
        step = _DEFAULT_PHYSICS_WORLD_STEP_SIZE
    if repeat is None:
        repeat = _DEFAULT_DECISION_REPEAT
    try:
        step_f, repeat_f = float(step), float(repeat)
    except (TypeError, ValueError) as exc:
        raise TelemetryError(
            f"Invalid timing config: physics_world_step_size={step!r}, decision_repeat={repeat!r}"
        ) from exc
    if not (math.isfinite(step_f) and step_f > 0 and math.isfinite(repeat_f) and repeat_f >= 1):
        raise TelemetryError(
            f"Invalid timing config: physics_world_step_size={step_f}, decision_repeat={repeat_f}"
        )
    dt = step_f * repeat_f
    if not math.isfinite(dt):
        raise TelemetryError(
            f"Decision timestep overflowed: physics_world_step_size={step_f} * decision_repeat={repeat_f}"
        )
    return dt


def _read_scalar(vehicle: Any, name: str) -> float:
    """Read a finite scalar attribute from the vehicle."""
    try:
        raw = getattr(vehicle, name)
    except AttributeError as exc:
        raise TelemetryError(f"Vehicle has no attribute '{name}'") from exc
    try:
        value = float(np.asarray(raw, dtype=np.float64).reshape(()))
    except (TypeError, ValueError) as exc:
        raise TelemetryError(f"vehicle.{name} is not a scalar number: {raw!r}") from exc
    if not math.isfinite(value):
        raise TelemetryError(f"vehicle.{name} is not finite: {value}")
    return value


def _as_action(raw: Any) -> Optional[np.ndarray]:
    """Return the first two entries of raw as float64, or None if unusable."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size < 2 or not np.all(np.isfinite(arr[:2])):
        return None
    return arr[:2]


class TelemetryExtractor:
    """Keeps previous measurements and produces the 6-value telemetry vector.

    Usage:
        extractor = TelemetryExtractor(dt)
        t0 = extractor.reset(vehicle)                  # after env reset
        t1 = extractor.update(vehicle, action)         # after every env step
    """

    def __init__(self, dt: float) -> None:
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be a positive finite number, got {dt}")
        self._dt = dt
        self._prev_speed = 0.0
        self._prev_heading = 0.0
        self._ready = False
        #: Where the last "previous action" came from: "reset", "vehicle" or "command".
        self.last_action_source = "reset"

    @property
    def dt(self) -> float:
        return self._dt

    def reset(self, vehicle: Any) -> np.ndarray:
        """Start a new episode: previous = current, yaw rate/accel/actions = 0."""
        speed = _read_scalar(vehicle, "speed")
        steering = _read_scalar(vehicle, "steering")
        heading = _read_scalar(vehicle, "heading_theta")
        self._prev_speed = speed
        self._prev_heading = heading
        self._ready = True
        self.last_action_source = "reset"
        return self._pack(speed, steering, 0.0, 0.0, 0.0, 0.0)

    def update(self, vehicle: Any, commanded_action: Any = None) -> np.ndarray:
        """Compute telemetry after an env step.

        ``commanded_action`` is only a fallback for the previous-action features,
        used when ``vehicle.current_action`` is missing or malformed.
        """
        if not self._ready:
            raise RuntimeError("TelemetryExtractor.reset() must be called before update().")

        speed = _read_scalar(vehicle, "speed")
        steering = _read_scalar(vehicle, "steering")
        heading = _read_scalar(vehicle, "heading_theta")

        delta_heading = (heading - self._prev_heading + math.pi) % (2.0 * math.pi) - math.pi
        yaw_rate = delta_heading / self._dt
        acceleration = (speed - self._prev_speed) / self._dt

        prev_action, source = self._resolve_previous_action(vehicle, commanded_action)
        packed = self._pack(speed, steering, yaw_rate, prev_action[0], prev_action[1], acceleration)

        # Commit state only after everything succeeded.
        self._prev_speed = speed
        self._prev_heading = heading
        self.last_action_source = source
        return packed

    @staticmethod
    def _resolve_previous_action(vehicle: Any, commanded_action: Any) -> tuple[np.ndarray, str]:
        applied = _as_action(getattr(vehicle, "current_action", None))
        if applied is not None:
            return applied, "vehicle"
        commanded = _as_action(commanded_action)
        if commanded is not None:
            return commanded, "command"
        raise TelemetryError(
            "Could not determine the previous action: vehicle.current_action is unusable "
            "and no valid commanded action was provided."
        )

    @staticmethod
    def _pack(*values: float) -> np.ndarray:
        vec = np.asarray(values, dtype=np.float64)
        out = vec.astype(np.float32)
        if out.shape != (TELEMETRY_DIM,) or not np.all(np.isfinite(out)):
            raise TelemetryError(f"Invalid telemetry vector: {dict(zip(TELEMETRY_FEATURE_NAMES, values))}")
        return out

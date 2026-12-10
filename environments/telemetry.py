"""Vehicle telemetry extraction for DriveMind.

Legacy observation v1 receives six telemetry values in this order:

    index  name                  source                              unit
    -----  --------------------  ----------------------------------  -----------
    0      speed_mps             vehicle.speed                       m/s
    1      steering              vehicle.steering                    normalized
    2      yaw_rate_radps        wrapped d(heading_theta) / dt       rad/s
    3      nav_checkpoint_x      next route checkpoint, forward      clipped / 50 m
    4      nav_checkpoint_y      next route checkpoint, lateral      clipped / 50 m
    5      acceleration_mps2     d(speed) / dt                       m/s^2

Observation v2 uses ``include_navigation_checkpoint=False`` and receives four
values: speed, steering, yaw rate and acceleration.  The three local route
waypoints live in a separate ``navigation`` observation key.

The navigation vector points at the next route checkpoint in the vehicle's
local frame. It is what tells the policy whether the route turns left or right
at a fork; the camera alone cannot distinguish a wrong branch from the correct
one. Positive lateral values are left, negative values are right, matching
MetaDrive's local-coordinate convention. The vector is divided by 50 m and
clipped to [-1, 1] so it stays in a bounded range.

Physical values are never silently repaired; invalid (NaN/inf/missing)
measurements raise ``TelemetryError`` instead of being guessed.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TELEMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "speed_mps",
    "steering",
    "yaw_rate_radps",
    "nav_checkpoint_x",
    "nav_checkpoint_y",
    "acceleration_mps2",
)
TELEMETRY_DIM: int = len(TELEMETRY_FEATURE_NAMES)

#: Telemetry used by observation v2, where navigation is a separate key.
TELEMETRY_FEATURE_NAMES_NO_NAV: tuple[str, ...] = (
    "speed_mps",
    "steering",
    "yaw_rate_radps",
    "acceleration_mps2",
)
TELEMETRY_DIM_NO_NAV: int = len(TELEMETRY_FEATURE_NAMES_NO_NAV)

# Scale for the local checkpoint vector. Long checkpoint distances saturate at
# 50 m; the sign and relative bearing remain useful.
_NAV_CHECKPOINT_SCALE_M = 50.0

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


def _read_navigation_checkpoint(vehicle: Any) -> tuple[float, float]:
    """Return the next route checkpoint in the vehicle frame, scaled/clipped.

    The second checkpoint is the end of the *next* reference lane. At a fork
    that point is on the chosen branch, so its lateral coordinate tells the
    policy which way the route turns. On the final road it collapses to the end
    of the current lane, which is the destination approach.
    """
    navigation = getattr(vehicle, "navigation", None)
    if navigation is None:
        raise TelemetryError("Vehicle has no navigation module")

    try:
        _checkpoint1, checkpoint2 = navigation.get_checkpoints()
        checkpoint = np.asarray(checkpoint2, dtype=np.float64).reshape(-1)
        position = np.asarray(vehicle.position, dtype=np.float64).reshape(-1)
        delta = checkpoint[:2] - position[:2]
        local = np.asarray(
            vehicle.convert_to_local_coordinates(delta, 0.0),
            dtype=np.float64,
        ).reshape(-1)
        forward = float(local[0])
        lateral = float(local[1])
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise TelemetryError(
            f"Could not read the navigation checkpoint: {exc}"
        ) from exc

    if not (math.isfinite(forward) and math.isfinite(lateral)):
        raise TelemetryError(
            f"Navigation checkpoint is not finite: forward={forward}, lateral={lateral}"
        )
    return (
        float(np.clip(forward / _NAV_CHECKPOINT_SCALE_M, -1.0, 1.0)),
        float(np.clip(lateral / _NAV_CHECKPOINT_SCALE_M, -1.0, 1.0)),
    )


class TelemetryExtractor:
    """Produces the 6-value telemetry vector for one MetaDrive vehicle.

    Usage:
        extractor = TelemetryExtractor(dt)
        t0 = extractor.reset(vehicle)                  # after env reset
        t1 = extractor.update(vehicle)                 # after every env step
    """

    def __init__(self, dt: float, include_navigation_checkpoint: bool = True) -> None:
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be a positive finite number, got {dt}")
        if not isinstance(include_navigation_checkpoint, bool):
            raise ValueError(
                "include_navigation_checkpoint must be a bool, got "
                f"{include_navigation_checkpoint!r}"
            )
        self._dt = dt
        self._include_navigation_checkpoint = include_navigation_checkpoint
        self._prev_speed = 0.0
        self._prev_heading = 0.0
        self._ready = False

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (
            TELEMETRY_FEATURE_NAMES
            if self._include_navigation_checkpoint
            else TELEMETRY_FEATURE_NAMES_NO_NAV
        )

    @property
    def dim(self) -> int:
        return len(self.feature_names)

    def _navigation_values(self, vehicle: Any) -> tuple[float, ...]:
        if not self._include_navigation_checkpoint:
            return ()
        return _read_navigation_checkpoint(vehicle)

    def reset(self, vehicle: Any) -> np.ndarray:
        """Start a new episode: previous = current, yaw rate/accel = 0."""
        speed = _read_scalar(vehicle, "speed")
        steering = _read_scalar(vehicle, "steering")
        heading = _read_scalar(vehicle, "heading_theta")
        nav = self._navigation_values(vehicle)
        self._prev_speed = speed
        self._prev_heading = heading
        self._ready = True
        return self._pack(speed, steering, 0.0, *nav, 0.0)

    def update(self, vehicle: Any) -> np.ndarray:
        """Compute telemetry after an env step."""
        if not self._ready:
            raise RuntimeError("TelemetryExtractor.reset() must be called before update().")

        speed = _read_scalar(vehicle, "speed")
        steering = _read_scalar(vehicle, "steering")
        heading = _read_scalar(vehicle, "heading_theta")
        nav = self._navigation_values(vehicle)

        delta_heading = (heading - self._prev_heading + math.pi) % (2.0 * math.pi) - math.pi
        yaw_rate = delta_heading / self._dt
        acceleration = (speed - self._prev_speed) / self._dt

        packed = self._pack(speed, steering, yaw_rate, *nav, acceleration)

        # Commit state only after everything succeeded.
        self._prev_speed = speed
        self._prev_heading = heading
        return packed

    def _pack(self, *values: float) -> np.ndarray:
        vec = np.asarray(values, dtype=np.float64)
        out = vec.astype(np.float32)
        if out.shape != (self.dim,) or not np.all(np.isfinite(out)):
            raise TelemetryError(
                "Invalid telemetry vector: "
                f"{dict(zip(self.feature_names, values))}"
            )
        return out

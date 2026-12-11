"""Reward shaping for DriveMind.

The legacy reward is still computed by :class:`environments.metadrive_env.DriveMindEnv`
for backward compatibility.  This module contains the opt-in v2 reward, which
replaces MetaDrive's dense driving/speed terms with a small set of bounded,
route-aware components.

The v2 reward is intentionally parameterised by physical units (m/s, metres,
seconds) rather than by raw action values.  That keeps the scale of each
component predictable when the target speed or episode horizon changes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional


def _finite_nonnegative(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return number


def _flag(info: Mapping[str, Any], key: str) -> bool:
    """Read an optional boolean flag without letting numpy scalars leak out."""
    value = info.get(key)
    if value is None:
        return False
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class RewardV2Config:
    """Coefficients for the opt-in, component-based DriveMind reward.

    The defaults are deliberately conservative: progress is rewarded only up
    to the target speed, collisions/out-of-road remain terminal penalties, and
    the steering-smoothness term is small enough to damp oscillation without
    preventing necessary turns.
    """

    target_speed_kmh: float = 35.0
    min_speed_kmh: float = 15.0
    safe_speed_kmh: float = 50.0

    progress_weight: float = 0.50
    time_penalty: float = 0.02
    lane_penalty: float = 0.05
    low_speed_penalty: float = 0.05
    overspeed_penalty: float = 0.20
    steering_smoothness_penalty: float = 0.05
    steering_deadband: float = 0.05

    success_bonus: float = 100.0
    out_of_road_penalty: float = 20.0
    crash_vehicle_penalty: float = 30.0
    crash_object_penalty: float = 30.0
    crash_sidewalk_penalty: float = 10.0

    # The route-progress delta is capped to this many target-speed steps.  One
    # step means progress reward saturates at the target speed, so PPO has no
    # incentive to speed beyond the target just to farm progress.  The cap also
    # prevents a route-completion jump at an intersection from paying a large
    # one-off bonus.
    max_progress_steps: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "target_speed_kmh",
            "min_speed_kmh",
            "safe_speed_kmh",
            "progress_weight",
            "time_penalty",
            "lane_penalty",
            "low_speed_penalty",
            "overspeed_penalty",
            "steering_smoothness_penalty",
            "steering_deadband",
            "success_bonus",
            "out_of_road_penalty",
            "crash_vehicle_penalty",
            "crash_object_penalty",
            "crash_sidewalk_penalty",
            "max_progress_steps",
        ):
            _finite_nonnegative(name, getattr(self, name))

        if self.target_speed_kmh <= 0.0:
            raise ValueError("target_speed_kmh must be > 0")
        if self.min_speed_kmh > self.target_speed_kmh:
            raise ValueError("min_speed_kmh must be <= target_speed_kmh")
        if self.safe_speed_kmh < self.target_speed_kmh:
            raise ValueError("safe_speed_kmh must be >= target_speed_kmh")
        if self.steering_deadband > 1.0:
            raise ValueError("steering_deadband must be <= 1")
        if self.max_progress_steps <= 0.0:
            raise ValueError("max_progress_steps must be > 0")


@dataclass(frozen=True)
class RewardV2Breakdown:
    """Signed reward components for one environment step."""

    progress: float
    time: float
    lane: float
    low_speed: float
    overspeed: float
    smoothness: float
    terminal: float
    total: float

    def as_info(self) -> dict[str, float]:
        return {
            "reward_progress": self.progress,
            "reward_time": self.time,
            "reward_lane": self.lane,
            "reward_low_speed": self.low_speed,
            "reward_overspeed": self.overspeed,
            "reward_smoothness": self.smoothness,
            "reward_terminal": self.terminal,
            "reward_total": self.total,
        }


class RewardV2:
    """Compute the opt-in v2 reward from physical state and route progress."""

    def __init__(self, config: Optional[RewardV2Config] = None) -> None:
        self.config = config or RewardV2Config()

    def _terminal(self, info: Mapping[str, Any]) -> Optional[tuple[float, str]]:
        """Return the terminal reward/reason, or None if this is not terminal."""
        cfg = self.config
        if _flag(info, "arrive_dest"):
            return cfg.success_bonus, "success"
        if _flag(info, "out_of_road") or _flag(info, "out_of_route"):
            return -cfg.out_of_road_penalty, "out_of_road"
        if _flag(info, "crash_vehicle"):
            return -cfg.crash_vehicle_penalty, "crash_vehicle"
        if _flag(info, "crash_object"):
            return -cfg.crash_object_penalty, "crash_object"
        if _flag(info, "crash_sidewalk"):
            return -cfg.crash_sidewalk_penalty, "crash_sidewalk"
        if _flag(info, "crash_human") or _flag(info, "crash_building"):
            return -cfg.crash_vehicle_penalty, "crash_agent"
        # MetaDrive also exposes a generic crash flag.  If a specific type is
        # unavailable, use the vehicle-crash magnitude rather than silently
        # dropping the terminal penalty.
        if _flag(info, "crash"):
            return -cfg.crash_vehicle_penalty, "crash"
        return None

    def compute(
        self,
        *,
        info: Mapping[str, Any],
        speed_mps: float,
        route_completion: Optional[float],
        previous_route_completion: Optional[float],
        total_length_m: Optional[float],
        lateral_m: Optional[float],
        lane_width_m: Optional[float],
        steering_delta: float,
        max_speed_kmh: float,
        dt: float,
        terminated: bool,
    ) -> RewardV2Breakdown:
        """Compute the reward for one step.

        ``terminated`` should be the environment's termination flag, not the
        truncation/time-limit flag.  A max-step truncation keeps the dense
        reward; a collision/out-of-road/success event replaces it with the
        terminal reward.
        """
        cfg = self.config
        speed_mps = max(0.0, float(speed_mps))
        dt = max(1e-9, float(dt))

        terminal = self._terminal(info) if terminated else None
        if terminal is not None:
            reward, _reason = terminal
            return RewardV2Breakdown(
                progress=0.0,
                time=0.0,
                lane=0.0,
                low_speed=0.0,
                overspeed=0.0,
                smoothness=0.0,
                terminal=reward,
                total=reward,
            )

        target_mps = cfg.target_speed_kmh / 3.6
        min_mps = cfg.min_speed_kmh / 3.6
        safe_mps = cfg.safe_speed_kmh / 3.6
        max_mps = max(0.0, float(max_speed_kmh)) / 3.6

        # Route progress in metres.  Using route length rather than raw
        # route_completion makes the reward independent of map length.
        if (
            route_completion is None
            or previous_route_completion is None
            or total_length_m is None
            or not math.isfinite(float(total_length_m))
            or float(total_length_m) <= 0.0
        ):
            progress_m = 0.0
        else:
            delta_fraction = float(route_completion) - float(previous_route_completion)
            progress_m = max(0.0, delta_fraction * float(total_length_m))

        max_progress_m = cfg.max_progress_steps * target_mps * dt
        progress_m = min(progress_m, max_progress_m)
        progress_fraction = max(0.0, min(1.0, progress_m / (target_mps * dt)))
        progress = cfg.progress_weight * progress_fraction

        time_component = -cfg.time_penalty

        if lateral_m is None or lane_width_m is None or lane_width_m <= 0.0:
            lane_component = 0.0
        else:
            lane_fraction = min(1.0, abs(float(lateral_m)) / (0.5 * float(lane_width_m)))
            lane_component = -cfg.lane_penalty * lane_fraction

        if speed_mps < min_mps:
            low_speed_component = -cfg.low_speed_penalty * min(
                1.0, (min_mps - speed_mps) / min_mps
            )
        else:
            low_speed_component = 0.0

        if max_mps > safe_mps and speed_mps > safe_mps:
            overspeed_component = -cfg.overspeed_penalty * min(
                1.0, (speed_mps - safe_mps) / (max_mps - safe_mps)
            )
        else:
            overspeed_component = 0.0

        deadband = cfg.steering_deadband
        if deadband >= 1.0:
            smoothness_component = 0.0
        else:
            smoothness_component = -cfg.steering_smoothness_penalty * max(
                0.0,
                min(1.0, (abs(float(steering_delta)) - deadband) / (1.0 - deadband)),
            )

        total = (
            progress
            + time_component
            + lane_component
            + low_speed_component
            + overspeed_component
            + smoothness_component
        )

        return RewardV2Breakdown(
            progress=progress,
            time=time_component,
            lane=lane_component,
            low_speed=low_speed_component,
            overspeed=overspeed_component,
            smoothness=smoothness_component,
            terminal=0.0,
            total=total,
        )

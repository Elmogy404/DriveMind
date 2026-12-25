"""Reward v3 for pure-RL MetaDrive driving.

Targets and components follow the requested urban driving setup:

* target speed 25 km/h, minimum 20 km/h, maximum 35 km/h;
* route-progress, speed-alignment, lane-keeping and heading-alignment terms;
* penalties for stopping, overspeed, collision, leaving the road and
  red-light/traffic-rule violations.

The reward is exposed as component values in ``info`` for diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional


def _nonnegative(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return number


def _flag(info: Mapping[str, Any], key: str) -> bool:
    value = info.get(key)
    if value is None:
        return False
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class RewardV3Config:
    target_speed_kmh: float = 25.0
    min_speed_kmh: float = 20.0
    max_speed_kmh: float = 35.0

    progress_weight: float = 0.50
    speed_reward: float = 0.10
    time_penalty: float = 0.01
    lane_penalty: float = 0.10
    heading_penalty: float = 0.10
    stop_penalty: float = 0.20
    overspeed_penalty: float = 0.30
    steering_smoothness_penalty: float = 0.02
    steering_deadband: float = 0.05
    yaw_rate_penalty: float = 0.0
    red_light_penalty: float = 20.0

    success_bonus: float = 100.0
    out_of_road_penalty: float = 20.0
    crash_vehicle_penalty: float = 30.0
    crash_object_penalty: float = 30.0
    crash_sidewalk_penalty: float = 10.0

    lead_following_penalty: float = 0.0
    lead_safe_headway_s: float = 2.0
    lead_min_gap_m: float = 3.0

    max_progress_steps: float = 1.0

    def __post_init__(self) -> None:
        names = (
            "target_speed_kmh",
            "min_speed_kmh",
            "max_speed_kmh",
            "progress_weight",
            "speed_reward",
            "time_penalty",
            "lane_penalty",
            "heading_penalty",
            "stop_penalty",
            "overspeed_penalty",
            "steering_smoothness_penalty",
            "steering_deadband",
            "yaw_rate_penalty",
            "red_light_penalty",
            "success_bonus",
            "out_of_road_penalty",
            "crash_vehicle_penalty",
            "crash_object_penalty",
            "crash_sidewalk_penalty",
            "lead_following_penalty",
            "lead_safe_headway_s",
            "lead_min_gap_m",
            "max_progress_steps",
        )
        for name in names:
            _nonnegative(name, getattr(self, name))
        if self.target_speed_kmh <= 0.0:
            raise ValueError("target_speed_kmh must be > 0")
        if not (self.min_speed_kmh <= self.target_speed_kmh <= self.max_speed_kmh):
            raise ValueError("speed bounds must satisfy min <= target <= max")
        if self.steering_deadband > 1.0:
            raise ValueError("steering_deadband must be <= 1")
        if self.max_progress_steps <= 0.0:
            raise ValueError("max_progress_steps must be > 0")


@dataclass(frozen=True)
class RewardV3Breakdown:
    progress: float
    speed: float
    time: float
    lane: float
    heading: float
    stop: float
    overspeed: float
    smoothness: float
    yaw_rate: float
    lead_following: float
    traffic_rule: float
    terminal: float
    total: float

    def as_info(self) -> dict[str, float]:
        return {
            "reward_progress": self.progress,
            "reward_speed": self.speed,
            "reward_time": self.time,
            "reward_lane": self.lane,
            "reward_heading": self.heading,
            "reward_stop": self.stop,
            "reward_overspeed": self.overspeed,
            "reward_smoothness": self.smoothness,
            "reward_yaw_rate": self.yaw_rate,
            "reward_lead_following": self.lead_following,
            "reward_traffic_rule": self.traffic_rule,
            "reward_terminal": self.terminal,
            "reward_total": self.total,
        }


class RewardV3:
    def __init__(self, config: Optional[RewardV3Config] = None) -> None:
        self.config = config or RewardV3Config()

    def _terminal(self, info: Mapping[str, Any]) -> Optional[tuple[float, str]]:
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
        heading_error_rad: Optional[float],
        steering_delta: float,
        yaw_rate_radps: float = 0.0,
        lead_gap_m: Optional[float] = None,
        lead_closing_speed_mps: float = 0.0,
        traffic_light_red: bool = False,
        traffic_light_violation: bool = False,
        dt: float,
        terminated: bool,
    ) -> RewardV3Breakdown:
        cfg = self.config
        speed_mps = max(0.0, float(speed_mps))
        dt = max(1e-9, float(dt))
        terminal = self._terminal(info) if terminated else None
        if terminal is not None:
            reward, _reason = terminal
            return RewardV3Breakdown(
                progress=0.0,
                speed=0.0,
                time=0.0,
                lane=0.0,
                heading=0.0,
                stop=0.0,
                overspeed=0.0,
                smoothness=0.0,
                yaw_rate=0.0,
                lead_following=0.0,
                traffic_rule=0.0,
                terminal=reward,
                total=reward,
            )

        target_mps = cfg.target_speed_kmh / 3.6
        min_mps = cfg.min_speed_kmh / 3.6
        max_mps = cfg.max_speed_kmh / 3.6
        speed_kmh = speed_mps * 3.6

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

        if lateral_m is None or lane_width_m is None or lane_width_m <= 0.0:
            lane_fraction = 0.0
        else:
            lane_fraction = min(
                1.0, abs(float(lateral_m)) / (0.5 * float(lane_width_m))
            )

        if heading_error_rad is None or not math.isfinite(float(heading_error_rad)):
            heading_fraction = 0.0
        else:
            heading_fraction = min(
                1.0, abs(float(heading_error_rad)) / (0.5 * math.pi)
            )

        # Gate progress on staying centred and aligned. This prevents a policy
        # from earning full progress reward while weaving on the lane boundary.
        alignment = max(
            0.0, 1.0 - 0.5 * lane_fraction - 0.5 * heading_fraction
        )
        progress = (
            cfg.progress_weight
            * max(0.0, min(1.0, progress_m / (target_mps * dt)))
            * alignment
        )

        # Speed alignment: triangular reward peaking at target, zero at both
        # bounds, stop penalty below min, overspeed penalty above max.
        if speed_kmh < cfg.min_speed_kmh:
            stop = -cfg.stop_penalty * min(
                1.0, (cfg.min_speed_kmh - speed_kmh) / max(1e-6, cfg.min_speed_kmh)
            )
            speed_component = 0.0
            overspeed = 0.0
        elif speed_kmh <= cfg.target_speed_kmh:
            span = max(1e-6, cfg.target_speed_kmh - cfg.min_speed_kmh)
            speed_component = cfg.speed_reward * min(
                1.0, (speed_kmh - cfg.min_speed_kmh) / span
            )
            stop = 0.0
            overspeed = 0.0
        elif speed_kmh <= cfg.max_speed_kmh:
            span = max(1e-6, cfg.max_speed_kmh - cfg.target_speed_kmh)
            speed_component = cfg.speed_reward * max(
                0.0, (cfg.max_speed_kmh - speed_kmh) / span
            )
            stop = 0.0
            overspeed = 0.0
        else:
            speed_component = 0.0
            stop = 0.0
            overspeed = -cfg.overspeed_penalty * min(
                1.0, (speed_kmh - cfg.max_speed_kmh) / max(1e-6, cfg.max_speed_kmh)
            )

        lane = -cfg.lane_penalty * lane_fraction
        heading = -cfg.heading_penalty * heading_fraction

        if cfg.steering_deadband >= 1.0:
            smoothness = 0.0
        else:
            smoothness = -cfg.steering_smoothness_penalty * max(
                0.0,
                min(
                    1.0,
                    (abs(float(steering_delta)) - cfg.steering_deadband)
                    / (1.0 - cfg.steering_deadband),
                ),
            )

        yaw_component = 0.0
        if cfg.yaw_rate_penalty > 0.0 and yaw_rate_radps is not None:
            try:
                yaw_abs = abs(float(yaw_rate_radps))
            except (TypeError, ValueError):
                yaw_abs = 0.0
            if math.isfinite(yaw_abs):
                yaw_component = -cfg.yaw_rate_penalty * min(1.0, yaw_abs)

        lead_component = 0.0
        if (
            cfg.lead_following_penalty > 0.0
            and lead_gap_m is not None
        ):
            try:
                gap = max(0.0, float(lead_gap_m))
            except (TypeError, ValueError):
                gap = None
            if gap is not None and math.isfinite(gap):
                try:
                    closing = max(0.0, float(lead_closing_speed_mps))
                except (TypeError, ValueError):
                    closing = 0.0
                if not math.isfinite(closing):
                    closing = 0.0
                # One-second lookahead projection for closing traffic.
                projected_gap = max(0.0, gap - closing * 1.0)
                safe_gap = max(
                    cfg.lead_min_gap_m,
                    cfg.lead_safe_headway_s * speed_mps,
                )
                if safe_gap > 0.0 and projected_gap < safe_gap:
                    fraction = min(
                        1.0, (safe_gap - projected_gap) / safe_gap
                    )
                    lead_component = -cfg.lead_following_penalty * fraction

        traffic_rule = 0.0
        if traffic_light_violation or (
            traffic_light_red and speed_kmh > cfg.min_speed_kmh
        ):
            traffic_rule = -cfg.red_light_penalty

        total = (
            progress
            + speed_component
            - cfg.time_penalty
            + lane
            + heading
            + stop
            + overspeed
            + smoothness
            + yaw_component
            + lead_component
            + traffic_rule
        )
        return RewardV3Breakdown(
            progress=progress,
            speed=speed_component,
            time=-cfg.time_penalty,
            lane=lane,
            heading=heading,
            stop=stop,
            overspeed=overspeed,
            smoothness=smoothness,
            yaw_rate=yaw_component,
            lead_following=lead_component,
            traffic_rule=traffic_rule,
            terminal=0.0,
            total=total,
        )

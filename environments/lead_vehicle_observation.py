"""Explicit lead-vehicle features extracted from lidar-detected vehicles (v8)."""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import numpy as np

LEAD_VEHICLE_FEATURE_NAMES: tuple[str, ...] = (
    "lead_exists",
    "lead_gap",
    "lead_closing_speed",
    "lead_ttc",
    "lead_lateral_offset",
    "lead_same_lane",
)
LEAD_VEHICLE_DIM = len(LEAD_VEHICLE_FEATURE_NAMES)

DEFAULT_LEAD_MAX_DISTANCE_M = 50.0
DEFAULT_LEAD_MAX_LATERAL_M = 8.0
DEFAULT_LEAD_SAME_LANE_M = 2.0
DEFAULT_LEAD_CLOSING_SCALE_MPS = 20.0
DEFAULT_LEAD_TTC_HORIZON_S = 5.0


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def extract_lead_vehicle_features(
    vehicle: Any,
    detected_objects: Optional[Iterable[Any]],
    *,
    max_distance_m: float = DEFAULT_LEAD_MAX_DISTANCE_M,
    max_lateral_m: float = DEFAULT_LEAD_MAX_LATERAL_M,
    same_lane_m: float = DEFAULT_LEAD_SAME_LANE_M,
    closing_scale_mps: float = DEFAULT_LEAD_CLOSING_SCALE_MPS,
    ttc_horizon_s: float = DEFAULT_LEAD_TTC_HORIZON_S,
) -> np.ndarray:
    output = np.zeros(LEAD_VEHICLE_DIM, dtype=np.float32)
    # No lead: gap/ttc are clear sentinels.
    output[1] = 1.0
    output[3] = 1.0
    if not detected_objects:
        return output
    try:
        ego_position = np.asarray(vehicle.position, dtype=np.float64).reshape(-1)[:2]
        ego_velocity = np.asarray(vehicle.velocity, dtype=np.float64).reshape(-1)[:2]
        heading = float(vehicle.heading_theta)
        forward_unit = np.array(
            [math.cos(heading), math.sin(heading)], dtype=np.float64
        )
        ego_speed = max(0.0, float(getattr(vehicle, "speed", 0.0)))
    except (AttributeError, TypeError, ValueError):
        return output

    best: Optional[tuple[float, float, float, float, float, bool]] = None
    for other in detected_objects:
        if other is vehicle:
            continue
        try:
            if not hasattr(other, "velocity"):
                continue
            other_position = np.asarray(other.position, dtype=np.float64).reshape(-1)[:2]
            delta = other_position - ego_position
            local = np.asarray(
                vehicle.convert_to_local_coordinates(delta, 0.0),
                dtype=np.float64,
            ).reshape(-1)
            forward, lateral = float(local[0]), float(local[1])
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
        if not (math.isfinite(forward) and math.isfinite(lateral)):
            continue
        if forward <= 0.1 or forward > max_distance_m:
            continue
        if abs(lateral) > max_lateral_m:
            continue
        try:
            other_velocity = np.asarray(other.velocity, dtype=np.float64).reshape(-1)[:2]
            relative_velocity = other_velocity - ego_velocity
            relative_forward_speed = float(np.dot(relative_velocity, forward_unit))
            # Positive closing speed means the ego is closing on the other car.
            closing_speed = -relative_forward_speed
        except (AttributeError, TypeError, ValueError):
            closing_speed = 0.0
        # Prefer vehicles in the ego lane; among candidates pick closest gap.
        in_lane = abs(lateral) <= same_lane_m
        candidate = (forward, lateral, closing_speed, in_lane, 0.0, False)
        if best is None:
            best = candidate
        else:
            best_in_lane = best[3]
            if in_lane != best_in_lane:
                if in_lane:
                    best = candidate
            elif forward < best[0]:
                best = candidate

    if best is None:
        return output
    gap, lateral, closing_speed, in_lane, _, _ = best
    ttc_s = gap / max(closing_speed, 0.1) if closing_speed > 0.0 else ttc_horizon_s
    output[0] = 1.0
    output[1] = _clip(gap / max_distance_m, 0.0, 1.0)
    output[2] = _clip(closing_speed / closing_scale_mps)
    output[3] = _clip(ttc_s / ttc_horizon_s, 0.0, 1.0)
    lateral_scale = same_lane_m if same_lane_m > 0 else 1.0
    output[4] = _clip(lateral / lateral_scale)
    output[5] = 1.0 if in_lane else 0.0
    return output

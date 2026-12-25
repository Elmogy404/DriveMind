"""Route-aware navigation planner features for observation v6.

The planner extracts a compact, normalized vector describing the selected
MetaDrive route relative to the ego vehicle:

    [0] next waypoint forward / scale
    [1] next waypoint lateral / scale
    [2] distance to next waypoint / scale
    [3] distance to target waypoint (route destination) / scale
    [4] heading error relative to the route / pi
    [5] signed road curvature / curvature_scale
    [6] distance to next turn / turn_horizon_m
    [7] signed heading change of next turn / pi
    [8] next-waypoint valid flag
    [9] next-turn valid flag
    [10] route-valid flag

The route sampling is shared with the v5 15-waypoint extractor, so both
observation contracts use the same selected-route geometry.  All outputs are
finite float32 values bounded in [-1, 1] (distances and flags are in [0, 1]).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .navigation import _fallback_points, _to_local
from .rl_observation import sample_route_geometry

NAV_PLANNER_FEATURE_NAMES: tuple[str, ...] = (
    "next_waypoint_forward",
    "next_waypoint_lateral",
    "next_waypoint_distance",
    "target_waypoint_distance",
    "heading_error",
    "road_curvature",
    "next_turn_distance",
    "next_turn_direction",
    "next_waypoint_valid",
    "next_turn_valid",
    "route_valid",
)
NAV_PLANNER_DIM = len(NAV_PLANNER_FEATURE_NAMES)

NAV_PLANNER_NEXT_WAYPOINT_M = 4.0
NAV_PLANNER_CURVATURE_WINDOW_M = 4.0
NAV_PLANNER_CURVATURE_SCALE = 0.2  # 1 / (5 m radius)
NAV_PLANNER_TURN_HORIZON_M = 60.0
NAV_PLANNER_TURN_THRESHOLD_RAD = math.radians(25.0)
NAV_PLANNER_TURN_ONSET_TOLERANCE_RAD = math.radians(2.0)


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _point_at(
    points: np.ndarray,
    cumulative: np.ndarray,
    distance: float,
) -> Optional[np.ndarray]:
    if points.shape[0] < 2 or cumulative.shape[0] < 2:
        return None
    last = float(cumulative[-1])
    if last <= 0.0:
        return None
    d = max(0.0, min(last, float(distance)))
    x = float(np.interp(d, cumulative, points[:, 0]))
    y = float(np.interp(d, cumulative, points[:, 1]))
    point = np.array([x, y], dtype=np.float64)
    if not np.all(np.isfinite(point)):
        return None
    return point


def _route_heading(
    points: np.ndarray,
    cumulative: np.ndarray,
    *,
    window_m: float = 1.0,
) -> Optional[float]:
    """Return the forward route tangent heading near the ego start point."""
    if len(points) < 2:
        return None
    last = float(cumulative[-1])
    if last < 0.05:
        return None
    p0 = _point_at(points, cumulative, 0.0)
    p1 = _point_at(points, cumulative, min(max(window_m, 0.05), last))
    if p0 is None or p1 is None:
        return None
    delta = p1 - p0
    if float(np.linalg.norm(delta)) < 1e-6:
        return None
    return float(math.atan2(float(delta[1]), float(delta[0])))


def _menger_curvature(
    points: np.ndarray,
    cumulative: np.ndarray,
    span_m: float,
) -> float:
    """Signed curvature (1/m) over a short span of the route polyline.

    Positive values indicate a left/CCW bend in the world frame, matching
    MetaDrive's heading-theta convention.
    """
    if len(points) < 2:
        return 0.0
    last = float(cumulative[-1])
    span = min(float(span_m), last)
    if span < 0.25:
        return 0.0
    p0 = _point_at(points, cumulative, 0.0)
    p1 = _point_at(points, cumulative, span * 0.5)
    p2 = _point_at(points, cumulative, span)
    if p0 is None or p1 is None or p2 is None:
        return 0.0
    a_vec = p1 - p0
    b_vec = p2 - p1
    c_vec = p2 - p0
    a = float(np.linalg.norm(a_vec))
    b = float(np.linalg.norm(b_vec))
    c = float(np.linalg.norm(c_vec))
    if min(a, b, c) < 1e-6:
        return 0.0
    cross = float(a_vec[0] * b_vec[1] - a_vec[1] * b_vec[0])
    curvature = 2.0 * cross / (a * b * c)
    return curvature if math.isfinite(curvature) else 0.0


def _find_next_turn(
    points: np.ndarray,
    cumulative: np.ndarray,
    *,
    horizon_m: float,
    threshold_rad: float,
    onset_tolerance_rad: float,
) -> Optional[tuple[float, float]]:
    """Return ``(distance_to_turn_onset_m, signed_heading_change_rad)``.

    Turn detection walks the dense route polyline (0.5 m spacing), compares
    segment headings with the initial route heading, and finds the first
    forward segment where the heading deviation exceeds ``threshold_rad``.
    It then walks backward while the deviation remains above
    ``onset_tolerance_rad`` to report the beginning of the turn rather than
    the point where the threshold was crossed.
    """
    if len(points) < 3:
        return None
    base_heading = _route_heading(points, cumulative, window_m=1.0)
    if base_heading is None:
        return None

    entries: list[tuple[int, float]] = []
    for index in range(len(points) - 1):
        start_distance = float(cumulative[index])
        if start_distance > horizon_m + 1e-9:
            break
        delta = points[index + 1] - points[index]
        if float(np.linalg.norm(delta)) < 1e-6:
            continue
        heading = float(math.atan2(float(delta[1]), float(delta[0])))
        deviation = _wrap_angle(heading - base_heading)
        entries.append((index, deviation))

    detection_position: Optional[int] = None
    for position, (_index, deviation) in enumerate(entries):
        if abs(deviation) >= float(threshold_rad):
            detection_position = position
            break
    if detection_position is None:
        return None

    onset_position = detection_position
    detection_deviation = entries[detection_position][1]
    detection_positive = detection_deviation >= 0.0
    while onset_position > 0:
        previous_deviation = entries[onset_position - 1][1]
        same_sign = (previous_deviation >= 0.0) == detection_positive
        if same_sign and abs(previous_deviation) > onset_tolerance_rad:
            onset_position -= 1
        else:
            break

    onset_segment_index = entries[onset_position][0]
    onset_distance = float(cumulative[onset_segment_index])
    if onset_distance > horizon_m + 1e-6:
        return None
    return onset_distance, detection_deviation


def _lane_heading_error(vehicle: Any) -> Optional[float]:
    """Fallback heading error relative to the current MetaDrive reference lane."""
    try:
        navigation = vehicle.navigation
        lanes = navigation.current_ref_lanes
        lane_number = 0
        lane_index = getattr(vehicle, "lane_index", None)
        if isinstance(lane_index, (tuple, list)) and len(lane_index) >= 3:
            lane_number = max(0, int(lane_index[2]))
        lane = lanes[min(lane_number, len(lanes) - 1)]
        longitudinal, _ = lane.local_coordinates(vehicle.position)
        lane_heading = float(lane.heading_theta_at(float(longitudinal) + 1.0))
        vehicle_heading = float(getattr(vehicle, "heading_theta"))
        error = _wrap_angle(vehicle_heading - lane_heading)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None
    return error if math.isfinite(error) else None


class RoutePlannerExtractor:
    """Build the normalized navigation-planner vector for one ego vehicle."""

    def __init__(
        self,
        *,
        scale_m: float = 100.0,
        next_waypoint_m: float = NAV_PLANNER_NEXT_WAYPOINT_M,
        curvature_window_m: float = NAV_PLANNER_CURVATURE_WINDOW_M,
        curvature_scale: float = NAV_PLANNER_CURVATURE_SCALE,
        turn_horizon_m: float = NAV_PLANNER_TURN_HORIZON_M,
        turn_threshold_rad: float = NAV_PLANNER_TURN_THRESHOLD_RAD,
        turn_onset_tolerance_rad: float = NAV_PLANNER_TURN_ONSET_TOLERANCE_RAD,
    ) -> None:
        numeric = {
            "scale_m": scale_m,
            "next_waypoint_m": next_waypoint_m,
            "curvature_window_m": curvature_window_m,
            "curvature_scale": curvature_scale,
            "turn_horizon_m": turn_horizon_m,
            "turn_threshold_rad": turn_threshold_rad,
            "turn_onset_tolerance_rad": turn_onset_tolerance_rad,
        }
        for name, value in numeric.items():
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite positive number, got {value!r}") from exc
            if not math.isfinite(number) or number <= 0.0:
                raise ValueError(f"{name} must be a finite positive number, got {value!r}")
            setattr(self, name, number)
        if self.turn_onset_tolerance_rad > self.turn_threshold_rad:
            raise ValueError(
                "turn_onset_tolerance_rad must be <= turn_threshold_rad"
            )

    @property
    def shape(self) -> tuple[int]:
        return (NAV_PLANNER_DIM,)

    @property
    def max_lookahead_m(self) -> float:
        return max(
            self.next_waypoint_m,
            self.curvature_window_m,
            self.turn_horizon_m,
        ) + 2.0

    def extract(
        self,
        vehicle: Any,
        *,
        route_completion: Optional[float] = None,
    ) -> np.ndarray:
        output = np.zeros(self.shape, dtype=np.float32)
        # Sentinel: no detected turn within the horizon.
        output[6] = 1.0

        navigation = getattr(vehicle, "navigation", None)
        if navigation is None:
            return output

        points, cumulative = sample_route_geometry(
            navigation, vehicle, self.max_lookahead_m
        )
        points_array = (
            np.asarray(points, dtype=np.float64)
            if len(points) >= 2
            else np.zeros((0, 2), dtype=np.float64)
        )
        cumulative_array = (
            np.asarray(cumulative, dtype=np.float64)
            if len(cumulative) >= 2
            else np.zeros((0,), dtype=np.float64)
        )
        has_dense_route = points_array.shape[0] >= 2 and cumulative_array.shape[0] >= 2

        fallback = _fallback_points(navigation)
        route_valid = has_dense_route or bool(fallback)
        output[10] = 1.0 if route_valid else 0.0

        # 0-2, 8: next waypoint relative position and distance.
        next_point: Optional[np.ndarray] = None
        if has_dense_route:
            next_point = _point_at(
                points_array,
                cumulative_array,
                self.next_waypoint_m,
            )
        if next_point is None and fallback:
            next_point = fallback[0]
        if next_point is not None:
            local = _to_local(vehicle, next_point)
            if local is not None:
                forward, lateral = local
                distance = math.hypot(forward, lateral)
                output[0] = _clip(forward / self.scale_m)
                output[1] = _clip(lateral / self.scale_m)
                output[2] = _clip(distance / self.scale_m, 0.0, 1.0)
                output[8] = 1.0

        # 3: remaining route distance to the target/destination.
        total_length = _finite_or_none(getattr(navigation, "total_length", None))
        completion = _finite_or_none(route_completion)
        if completion is None:
            try:
                completion = _finite_or_none(navigation.route_completion)
            except (AttributeError, TypeError, ValueError, ZeroDivisionError):
                completion = None
        if (
            total_length is not None
            and total_length > 0.0
            and completion is not None
        ):
            remaining = max(0.0, 1.0 - max(0.0, min(1.0, completion))) * total_length
            output[3] = _clip(remaining / self.scale_m, 0.0, 1.0)

        # 4: heading error relative to the selected route.
        heading_error: Optional[float] = None
        route_heading: Optional[float] = None
        try:
            lane = getattr(vehicle, "lane", None)
            if lane is not None and hasattr(lane, "heading_theta_at"):
                longitudinal, _ = lane.local_coordinates(vehicle.position)
                candidate_heading = float(lane.heading_theta_at(float(longitudinal)))
                if math.isfinite(candidate_heading):
                    route_heading = candidate_heading
        except (AttributeError, IndexError, TypeError, ValueError):
            route_heading = None
        if route_heading is None and has_dense_route:
            route_heading = _route_heading(
                points_array, cumulative_array, window_m=1.0
            )
        if route_heading is not None:
            vehicle_heading = _finite_or_none(
                getattr(vehicle, "heading_theta", None)
            )
            if vehicle_heading is not None:
                heading_error = _wrap_angle(vehicle_heading - route_heading)
        if heading_error is None:
            heading_error = _lane_heading_error(vehicle)
        if heading_error is not None:
            output[4] = _clip(heading_error / math.pi)

        # 5: signed local road curvature.
        if has_dense_route:
            curvature = _menger_curvature(
                points_array,
                cumulative_array,
                self.curvature_window_m,
            )
            output[5] = _clip(curvature / self.curvature_scale)

        # 6-7, 9: distance/direction/validity of the next turn.
        turn = _find_next_turn(
            points_array,
            cumulative_array,
            horizon_m=self.turn_horizon_m,
            threshold_rad=self.turn_threshold_rad,
            onset_tolerance_rad=self.turn_onset_tolerance_rad,
        ) if has_dense_route else None
        if turn is not None:
            turn_distance, turn_direction = turn
            output[6] = _clip(turn_distance / self.turn_horizon_m, 0.0, 1.0)
            output[7] = _clip(turn_direction / math.pi)
            output[9] = 1.0
        else:
            output[6] = 1.0
            output[7] = 0.0
            output[9] = 0.0

        if not np.all(np.isfinite(output)):
            output = np.nan_to_num(output, nan=0.0, posinf=1.0, neginf=-1.0)
            output = np.clip(output, -1.0, 1.0).astype(np.float32)
        return output

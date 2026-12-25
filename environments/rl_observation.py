"""Observation v5 for pure-RL camera + sensor driving in MetaDrive.

Observation dictionary:

    image:         uint8 (84, 84, 3, 1) front RGB camera frame
    telemetry:     float32 (4,) speed, steering, yaw rate, acceleration
    waypoints:     float32 (15, 3) next 15 route waypoints
                   [forward/scale, lateral/scale, valid]
    gps_imu:       float32 (10,) normalized route-relative pose and dynamics
    traffic_light: float32 (4,) one-hot [red, yellow, green, unknown]

The 15 waypoints are sampled along MetaDrive's selected route at evenly spaced
lookahead distances.  When the map has no traffic light manager for the ego
lane, the traffic-light vector is ``[0, 0, 0, 1]`` (unknown / no light).
Note: the default ``MetaDriveEnv`` procedural maps never register
``ScenarioLightManager``, so in the current simulation this vector is always
``[0, 0, 0, 1]`` and carries no information.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np

from .navigation import _fallback_points, _route_index, _to_local

V5_WAYPOINT_COUNT = 15
V5_WAYPOINT_FEATURES = 3
V5_WAYPOINT_SHAPE = (V5_WAYPOINT_COUNT, V5_WAYPOINT_FEATURES)
V5_WAYPOINT_SCALE_M = 100.0
V5_WAYPOINT_HORIZON_M = 60.0
V5_WAYPOINT_START_M = 4.0

V5_GPS_IMU_DIM = 10
V5_TRAFFIC_LIGHT_DIM = 4


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def sample_route_geometry(
    navigation: Any,
    vehicle: Any,
    needed_m: float,
) -> tuple[list[np.ndarray], list[float]]:
    """Sample world-frame points and cumulative arc lengths along the route.

    Shared by the v5 waypoint extractor and the v6 navigation planner so both
    consume exactly the same selected-route geometry.
    """
    points: list[np.ndarray] = []
    cumulative: list[float] = []
    route_index = _route_index(navigation, vehicle)
    if route_index is None:
        return points, cumulative
    try:
        checkpoints = list(navigation.checkpoints)
    except (AttributeError, TypeError):
        return points, cumulative
    active_lane = getattr(vehicle, "lane", None)
    for segment in range(route_index, len(checkpoints) - 1):
        try:
            lanes = navigation.map.road_network.graph[
                checkpoints[segment]
            ][checkpoints[segment + 1]]
            if not lanes:
                break
        except (AttributeError, KeyError, IndexError, TypeError):
            break
        # Prefer a lane close to the ego lane on the first segment, else
        # the road-reference lane (middle lane) as in v2 waypoints.
        lane = None
        if segment == route_index and active_lane is not None:
            try:
                lane = lanes[0]
                for candidate in lanes:
                    if getattr(candidate, "index", None) == getattr(
                        active_lane, "index", object()
                    ):
                        lane = candidate
                        break
            except (AttributeError, IndexError, TypeError):
                lane = None
        if lane is None:
            try:
                lane = lanes[0]
            except (IndexError, TypeError):
                break
        try:
            length = float(lane.length)
            width = float(lane.width)
            lateral = 0.0
            if segment != route_index or active_lane is None:
                lateral = (float(len(lanes)) / 2.0 - 0.5) * width
            if segment == route_index:
                long0, _ = lane.local_coordinates(vehicle.position)
                start_long = max(0.0, min(length, float(long0)))
            else:
                start_long = 0.0
        except (AttributeError, IndexError, TypeError, ValueError):
            break
        step = 0.5
        long_values = np.arange(start_long, length + 1e-6, step)
        if long_values.size == 0 or long_values[-1] < length - 1e-6:
            long_values = np.append(long_values, length)
        for long_value in long_values:
            try:
                point = np.asarray(
                    lane.position(float(long_value), float(lateral)),
                    dtype=np.float64,
                ).reshape(-1)[:2]
            except (AttributeError, IndexError, TypeError, ValueError):
                continue
            if point.size < 2 or not np.all(np.isfinite(point)):
                continue
            if points:
                previous = points[-1]
                distance = float(np.linalg.norm(point - previous))
                if distance < 1e-6:
                    continue
                cumulative.append(cumulative[-1] + distance)
            else:
                cumulative.append(0.0)
            points.append(point)
            if cumulative and cumulative[-1] >= needed_m:
                break
        if cumulative and cumulative[-1] >= needed_m:
            break
    return points, cumulative


class RouteWaypointExtractor15:
    """Sample the next 15 points along the selected route in ego frame."""

    def __init__(
        self,
        *,
        count: int = V5_WAYPOINT_COUNT,
        horizon_m: float = V5_WAYPOINT_HORIZON_M,
        start_m: float = V5_WAYPOINT_START_M,
        scale_m: float = V5_WAYPOINT_SCALE_M,
    ) -> None:
        if int(count) < 1:
            raise ValueError("count must be >= 1")
        if not (math.isfinite(horizon_m) and horizon_m > 0.0):
            raise ValueError("horizon_m must be > 0")
        if not (math.isfinite(start_m) and start_m > 0.0):
            raise ValueError("start_m must be > 0")
        if not (math.isfinite(scale_m) and scale_m > 0.0):
            raise ValueError("scale_m must be > 0")
        self.count = int(count)
        self.horizon_m = float(horizon_m)
        self.start_m = float(start_m)
        self.scale_m = float(scale_m)
        self.distances = np.linspace(self.start_m, self.horizon_m, self.count)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.count, V5_WAYPOINT_FEATURES)

    def _route_samples(
        self,
        navigation: Any,
        vehicle: Any,
        needed_m: float,
    ) -> tuple[list[np.ndarray], list[float]]:
        return sample_route_geometry(navigation, vehicle, needed_m)

    def extract(self, vehicle: Any) -> np.ndarray:
        output = np.zeros(self.shape, dtype=np.float32)
        navigation = getattr(vehicle, "navigation", None)
        if navigation is None:
            return output

        points, cumulative = self._route_samples(
            navigation, vehicle, float(self.distances[-1]) + 2.0
        )
        if len(points) >= 2:
            array = np.asarray(points, dtype=np.float64)
            cumulative_array = np.asarray(cumulative, dtype=np.float64)
            for index, distance in enumerate(self.distances):
                x = float(np.interp(distance, cumulative_array, array[:, 0]))
                y = float(np.interp(distance, cumulative_array, array[:, 1]))
                local = _to_local(vehicle, np.array([x, y]))
                if local is None:
                    continue
                forward, lateral = local
                output[index, 0] = _clip(forward / self.scale_m)
                output[index, 1] = _clip(lateral / self.scale_m)
                output[index, 2] = 1.0
            return output

        # Fallback to MetaDrive's two public checkpoints, repeated along a
        # straight line; mark unavailable points invalid rather than guessing.
        fallback = _fallback_points(navigation)
        if fallback:
            local_points = []
            for point in fallback:
                local = _to_local(vehicle, point)
                if local is not None:
                    local_points.append(local)
            for index, (forward, lateral) in enumerate(local_points[: self.count]):
                output[index, 0] = _clip(forward / self.scale_m)
                output[index, 1] = _clip(lateral / self.scale_m)
                output[index, 2] = 1.0
        return output


def extract_gps_imu(
    vehicle: Any,
    *,
    route_completion: Optional[float] = None,
    dt: float = 0.1,
    heading_error: Optional[float] = None,
    lateral_m: Optional[float] = None,
    lane_width_m: Optional[float] = None,
    yaw_rate: Optional[float] = None,
    acceleration: Optional[float] = None,
) -> np.ndarray:
    """Return a normalized 10-value route-relative GPS/IMU/dynamics vector."""
    speed = _finite(getattr(vehicle, "speed", 0.0))
    steering = _finite(getattr(vehicle, "steering", 0.0))
    yaw_rate = (
        _finite(yaw_rate)
        if yaw_rate is not None
        else _finite(getattr(vehicle, "yaw_rate", 0.0), 0.0)
    )
    acceleration = (
        _finite(acceleration)
        if acceleration is not None
        else _finite(getattr(vehicle, "acceleration", 0.0), 0.0)
    )
    try:
        last_action = vehicle.last_current_action[-1]
        last_steer = _finite(last_action[0])
        last_throttle = _finite(last_action[1])
    except (AttributeError, IndexError, TypeError, KeyError):
        last_steer = 0.0
        last_throttle = 0.0

    if heading_error is None or lateral_m is None or lane_width_m is None:
        try:
            lanes = vehicle.navigation.current_ref_lanes
            lane_num = 0
            lane_index = getattr(vehicle, "lane_index", None)
            if isinstance(lane_index, (tuple, list)) and len(lane_index) >= 3:
                lane_num = max(0, int(lane_index[2]))
            lane = lanes[min(lane_num, len(lanes) - 1)]
            long, lateral = lane.local_coordinates(vehicle.position)
            lane_width = float(lane.width)
            lane_heading = float(lane.heading_theta_at(float(long) + 1.0))
            if heading_error is None:
                heading_error = _wrap_angle(
                    _finite(getattr(vehicle, "heading_theta", 0.0)) - lane_heading
                )
            if lateral_m is None:
                lateral_m = float(lateral)
            if lane_width_m is None:
                lane_width_m = lane_width
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
    heading_error = _finite(heading_error, 0.0)
    lateral_m = _finite(lateral_m, 0.0)
    lane_width_m = max(1e-3, _finite(lane_width_m, 3.5))
    if route_completion is None:
        try:
            route_completion = float(vehicle.navigation.route_completion)
        except (AttributeError, TypeError, ValueError):
            route_completion = 0.0
    gps_imu = np.array(
        [
            _clip(speed / 20.0, -5.0, 5.0),
            _clip(steering),
            _clip(yaw_rate / 2.0),
            _clip(acceleration / 5.0),
            _clip(heading_error / math.pi),
            _clip(lateral_m / (0.5 * lane_width_m)),
            _clip(_finite(route_completion), 0.0, 1.0),
            _clip(last_steer),
            _clip(last_throttle),
            1.0,
        ],
        dtype=np.float32,
    )
    return gps_imu


def extract_traffic_light(env: Any, vehicle: Any) -> np.ndarray:
    """Return a one-hot [red, yellow, green, unknown] traffic-light vector."""
    output = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    raw_env = getattr(env, "_env", env)
    engine = getattr(raw_env, "engine", None)
    if engine is None:
        return output
    managers = getattr(engine, "managers", None)
    if not isinstance(managers, Mapping):
        return output
    light_manager = managers.get("light_manager")
    if light_manager is None:
        return output
    try:
        lane = getattr(vehicle, "lane", None)
        lane_index = getattr(lane, "index", None)
        if lane_index is None:
            lane_index = getattr(vehicle, "lane_index", None)
        if not getattr(light_manager, "has_traffic_light", lambda _x: False)(
            lane_index
        ):
            return output
        status = None
        mapping = getattr(light_manager, "_lane_index_to_obj", {})
        light_obj = mapping.get(lane_index)
        if light_obj is not None:
            status = getattr(light_obj, "status", None)
        text = str(status or "").upper()
        if "RED" in text or "STOP" in text:
            output[:] = [1.0, 0.0, 0.0, 0.0]
        elif "YELLOW" in text or "CAUTION" in text:
            output[:] = [0.0, 1.0, 0.0, 0.0]
        elif "GREEN" in text or "GO" in text:
            output[:] = [0.0, 0.0, 1.0, 0.0]
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return output

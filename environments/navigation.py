"""Local route-waypoint observations for DriveMind.

The legacy telemetry vector contains one navigation checkpoint.  The opt-in
navigation observation in this module exposes the next three route lane
endpoints in the ego vehicle's local frame:

    [forward_m / scale, lateral_m / scale, valid] x 3

The points are taken from the route selected by MetaDrive's navigation module,
not from the nearest lane.  This matters at forks: the first two points are the
ends of the current and next reference lanes, and the third is the end of the
following route lane.  Each point is the centre of the lane matching the ego
vehicle's lane number (clamped per segment), rather than the centre of the
whole road; this avoids steering an outer-lane vehicle across the road.

The third point is not exposed directly by MetaDrive 0.4.3's public
``get_checkpoints()`` API, so it is reconstructed from the route node list.
If the route is shorter than three segments, the missing points are zeroed and
marked invalid.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

WAYPOINT_COUNT = 3
WAYPOINT_FEATURES = 3  # forward, lateral, valid
NAVIGATION_SHAPE = (WAYPOINT_COUNT, WAYPOINT_FEATURES)
NAVIGATION_DIM = WAYPOINT_COUNT * WAYPOINT_FEATURES
DEFAULT_WAYPOINT_SCALE_M = 100.0


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _road_nodes(road: Any) -> Optional[tuple[Any, Any]]:
    try:
        return road.start_node, road.end_node
    except AttributeError:
        return None


def _route_index(navigation: Any, vehicle: Any) -> Optional[int]:
    """Find the current road segment in ``navigation.checkpoints``.

    The route list is public on MetaDrive 0.4.3's NodeNetworkNavigation.  We
    deliberately avoid the private ``_target_checkpoints_index`` so the helper
    degrades cleanly if that implementation detail changes.
    """
    try:
        checkpoints = list(navigation.checkpoints)
    except (AttributeError, TypeError):
        return None
    if len(checkpoints) < 2:
        return None

    current_road = getattr(navigation, "current_road", None)
    road_nodes = _road_nodes(current_road)
    if road_nodes is not None:
        start, end = road_nodes
        for index in range(len(checkpoints) - 1):
            if checkpoints[index] == start and checkpoints[index + 1] == end:
                return index
        # The current road may be represented with a slightly different node
        # label after a lane transition; fall back to the start node.
        for index in range(len(checkpoints) - 1):
            if checkpoints[index] == start:
                return index

    # A lane index is (start_node, end_node, lane_number) in NodeRoadNetwork.
    lane_index = getattr(vehicle, "lane_index", None)
    if isinstance(lane_index, (tuple, list)) and len(lane_index) >= 2:
        start, end = lane_index[0], lane_index[1]
        for index in range(len(checkpoints) - 1):
            if checkpoints[index] == start and checkpoints[index + 1] == end:
                return index

    return None


def _current_lane_number(vehicle: Any) -> int:
    """Return the ego vehicle's lane number within its current road."""
    lane_index = getattr(vehicle, "lane_index", None)
    if isinstance(lane_index, (tuple, list)) and len(lane_index) >= 3:
        try:
            return max(0, int(lane_index[2]))
        except (TypeError, ValueError):
            pass
    return 0


def _lane_endpoint(
    navigation: Any,
    start: Any,
    end: Any,
    lane_number: int,
) -> Optional[np.ndarray]:
    """Return the centre of the selected lane on the route segment start->end.

    The selected lane follows the ego vehicle's lane number, clamped to the
    number of lanes available on each route segment.  Pointing at the road
    centre instead (as MetaDrive's ``get_checkpoints`` does) makes a vehicle
    starting in an outer lane steer across the road for no reason.
    """
    try:
        lanes = navigation.map.road_network.graph[start][end]
        lane = lanes[min(max(0, lane_number), len(lanes) - 1)]
        point = lane.position(lane.length, 0.0)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    try:
        point_array = np.asarray(point, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if point_array.size < 2 or not np.all(np.isfinite(point_array[:2])):
        return None
    return point_array[:2]


def _to_local(vehicle: Any, point: np.ndarray) -> Optional[tuple[float, float]]:
    try:
        position = np.asarray(vehicle.position, dtype=np.float64).reshape(-1)[:2]
        delta = point[:2] - position
        local = np.asarray(
            vehicle.convert_to_local_coordinates(delta, 0.0),
            dtype=np.float64,
        ).reshape(-1)
        forward, lateral = float(local[0]), float(local[1])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None
    if not (math.isfinite(forward) and math.isfinite(lateral)):
        return None
    return forward, lateral


def _fallback_points(navigation: Any) -> list[np.ndarray]:
    """Use MetaDrive's two public checkpoints if route reconstruction fails."""
    try:
        first, second = navigation.get_checkpoints()
    except (AttributeError, IndexError, TypeError, ValueError):
        return []
    points: list[np.ndarray] = []
    for point in (first, second):
        try:
            array = np.asarray(point, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        if array.size >= 2 and np.all(np.isfinite(array[:2])):
            points.append(array[:2])
    return points


class WaypointExtractor:
    """Build the three local route waypoints for one ego vehicle."""

    def __init__(self, scale_m: float = DEFAULT_WAYPOINT_SCALE_M) -> None:
        try:
            scale = float(scale_m)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"scale_m must be a finite positive number, got {scale_m!r}") from exc
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale_m must be a finite positive number, got {scale_m!r}")
        self.scale_m = scale

    @property
    def shape(self) -> tuple[int, int]:
        return NAVIGATION_SHAPE

    def extract(self, vehicle: Any) -> np.ndarray:
        """Return a finite ``(3, 3)`` float32 waypoint array."""
        output = np.zeros(NAVIGATION_SHAPE, dtype=np.float32)
        navigation = getattr(vehicle, "navigation", None)
        if navigation is None:
            return output

        points: list[np.ndarray] = []
        route_index = _route_index(navigation, vehicle)
        lane_number = _current_lane_number(vehicle)
        if route_index is not None:
            try:
                checkpoints = list(navigation.checkpoints)
            except (AttributeError, TypeError):
                checkpoints = []
            for offset in range(WAYPOINT_COUNT):
                if route_index + offset + 1 >= len(checkpoints):
                    break
                point = _lane_endpoint(
                    navigation,
                    checkpoints[route_index + offset],
                    checkpoints[route_index + offset + 1],
                    lane_number,
                )
                if point is None:
                    break
                points.append(point)

        if not points:
            points = _fallback_points(navigation)
        if not points:
            return output

        for index, point in enumerate(points[:WAYPOINT_COUNT]):
            local = _to_local(vehicle, point)
            if local is None:
                continue
            forward, lateral = local
            output[index, 0] = np.clip(forward / self.scale_m, -1.0, 1.0)
            output[index, 1] = np.clip(lateral / self.scale_m, -1.0, 1.0)
            output[index, 2] = 1.0

        return output

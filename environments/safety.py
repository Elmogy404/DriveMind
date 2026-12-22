"""Hand-coded collision shield for the v4 lidar/state observation.

This is **not** part of the learned network.  It is used in two explicitly
separated roles:

1. as an optional teacher filter during DAgger training, so a student can
   learn defensive braking from expert trajectories; and
2. as a clearly-labelled external inference-time safety layer if desired.

The shield decodes the four nearest surrounding vehicles from the 275-d
MetaDrive observation (indices 19..34), predicts their closest approach over a
short horizon, and overrides throttle with braking when a close encounter is
likely.  It does not modify steering.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .expert_observation import EXPERT_OBSERVATION_DIM

# Other-vehicle block in the 275-d LidarStateObservation vector.
_OTHER_START = 19
_OTHER_END = 35

DEFAULT_SHIELD_DISTANCE_M = 10.0
DEFAULT_SHIELD_HORIZON_S = 1.0
DEFAULT_SHIELD_PREDICTED_DISTANCE_M = 3.0
DEFAULT_SHIELD_BRAKE_THROTTLE = -0.5
DEFAULT_EGO_MAX_SPEED_KMH = 80.0


def collision_shield_triggered(
    observation: Any,
    *,
    distance_threshold_m: float = DEFAULT_SHIELD_DISTANCE_M,
    horizon_s: float = DEFAULT_SHIELD_HORIZON_S,
    predicted_distance_m: float = DEFAULT_SHIELD_PREDICTED_DISTANCE_M,
    ego_max_speed_kmh: float = DEFAULT_EGO_MAX_SPEED_KMH,
) -> bool:
    """Return True when a surrounding vehicle is on a close-approach course."""
    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    if obs.shape != (EXPERT_OBSERVATION_DIM,):
        raise ValueError(
            f"Expected a ({EXPERT_OBSERVATION_DIM},) observation, got {obs.shape}."
        )
    rows = obs[_OTHER_START:_OTHER_END].reshape(4, 4)
    times = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
    for row in rows:
        if not np.any(row != 0.0):
            continue
        forward = (float(row[0]) * 2.0 - 1.0) * 50.0
        lateral = (float(row[1]) * 2.0 - 1.0) * 50.0
        current_distance = float(np.hypot(forward, lateral))
        if current_distance > distance_threshold_m:
            continue
        # Values are normalized relative velocities (other - ego) in km/h.
        rel_forward_mps = (float(row[2]) * 2.0 - 1.0) * ego_max_speed_kmh / 3.6
        rel_lateral_mps = (float(row[3]) * 2.0 - 1.0) * ego_max_speed_kmh / 3.6
        best = current_distance
        for time_s in times:
            if time_s > horizon_s:
                break
            predicted_forward = forward + rel_forward_mps * time_s
            predicted_lateral = lateral + rel_lateral_mps * time_s
            best = min(
                best,
                float(np.hypot(predicted_forward, predicted_lateral)),
            )
        if best < predicted_distance_m:
            return True
    return False


def apply_collision_shield(
    action: Any,
    observation: Any,
    *,
    distance_threshold_m: float = DEFAULT_SHIELD_DISTANCE_M,
    horizon_s: float = DEFAULT_SHIELD_HORIZON_S,
    predicted_distance_m: float = DEFAULT_SHIELD_PREDICTED_DISTANCE_M,
    brake_throttle: float = DEFAULT_SHIELD_BRAKE_THROTTLE,
    ego_max_speed_kmh: float = DEFAULT_EGO_MAX_SPEED_KMH,
) -> tuple[np.ndarray, bool]:
    """Return ``(possibly_braked_action, triggered)``."""
    governed = np.asarray(action, dtype=np.float32).reshape(-1).copy()
    if governed.shape != (2,):
        raise ValueError(
            f"Expected a (2,) action, got {governed.shape}."
        )
    triggered = collision_shield_triggered(
        observation,
        distance_threshold_m=distance_threshold_m,
        horizon_s=horizon_s,
        predicted_distance_m=predicted_distance_m,
        ego_max_speed_kmh=ego_max_speed_kmh,
    )
    if triggered:
        governed[1] = min(float(governed[1]), float(brake_throttle))
    return governed, triggered

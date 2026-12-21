"""MetaDrive privileged 275-d lidar/state observation helper.

The built-in MetaDrive PPO expert consumes ``LidarStateObservation`` with
240 lidar rays, ten navigation values and sixteen surrounding-vehicle values
(275 floats total).  MetaDrive's coordinate convention requires two lateral
navigation projections to be mirrored before they are fed to the expert
network; this is the same correction used by
``metadrive.examples.ppo_expert.obs_correction``.

The student trained in observation mode ``v4`` receives exactly the same
corrected vector.  Keeping the correction in one module guarantees that data
collection, training and evaluation cannot silently disagree.
"""

from __future__ import annotations

from typing import Any

import numpy as np

EXPERT_LIDAR_NUM_LASERS = 240
EXPERT_LIDAR_DISTANCE_M = 50.0
EXPERT_LIDAR_NUM_OTHERS = 4
EXPERT_OBSERVATION_DIM = 275

# Lateral projections of the two navigation checkpoints.  See the expert
# module in MetaDrive for the original ``obs_correction`` implementation.
_CORRECTED_INDICES = (10, 15)


class ExpertObservationError(ValueError):
    """Raised when a raw MetaDrive observation does not match the v4 contract."""


def correct_expert_observation(obs: Any) -> np.ndarray:
    """Return a corrected float32 copy of a raw 275-d MetaDrive observation."""

    array = np.asarray(obs, dtype=np.float32)
    if array.shape != (EXPERT_OBSERVATION_DIM,):
        raise ExpertObservationError(
            "Expert observation must have shape "
            f"({EXPERT_OBSERVATION_DIM},), got {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ExpertObservationError("Expert observation contains NaN/inf values.")
    corrected = array.copy()
    for index in _CORRECTED_INDICES:
        corrected[index] = 1.0 - corrected[index]
    return corrected

"""Contracts that are currently fixed for the PPO baseline.

The environment itself still accepts other camera resolutions and stack sizes,
but the PPO pipeline (feature extractor and evaluation) is intentionally locked
to the shapes below until the CNN is unlocked for other resolutions.
"""

from __future__ import annotations

#: Fixed image shape for the current PPO baseline: (height, width, channels, stack).
PPO_IMAGE_SHAPE: tuple[int, int, int, int] = (84, 84, 3, 3)

#: Fixed telemetry dimension for the current PPO baseline.
PPO_TELEMETRY_DIM: int = 6

#: Telemetry used by the navigation (v2) observation contract.
PPO_TELEMETRY_DIM_V2: int = 4

#: Local waypoint observation: (waypoints, [forward, lateral, valid]).
PPO_NAVIGATION_SHAPE: tuple[int, int] = (3, 3)
PPO_NAVIGATION_DIM: int = PPO_NAVIGATION_SHAPE[0] * PPO_NAVIGATION_SHAPE[1]

#: Sensor-fusion (v3) lidar vector.  MetaDrive laser 0 points forward.
PPO_LIDAR_DIM: int = 60
PPO_LIDAR_SHAPE: tuple[int] = (PPO_LIDAR_DIM,)

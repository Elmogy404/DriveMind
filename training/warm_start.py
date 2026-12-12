"""Warm-start a v3 sensor-fusion policy from a v2 camera policy.

The v3 extractor has the same image, telemetry and navigation branches as v2,
plus a new lidar branch.  Copying all matching parameters and zeroing the new
lidar columns of the fusion layer makes the initial v3 policy numerically
identical to the v2 camera policy: the lidar branch starts silent and PPO can
learn how much to trust it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

FUSION_FIRST_LAYER = "features_extractor.fusion.fusion_network.0.weight"


def warm_start_sensor_fusion(model: Any, source_path: Path) -> dict[str, int]:
    """Copy compatible v2 weights into ``model`` in place.

    Returns a small report with the number of tensors copied and skipped.
    Raises ``FileNotFoundError`` when the source checkpoint is missing.
    """
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    source_model = PPO.load(str(source_path), device="cpu")
    source = source_model.policy.state_dict()
    target = model.policy.state_dict()

    copied = 0
    skipped = 0
    for key, value in source.items():
        if key == FUSION_FIRST_LAYER:
            continue
        if key in target and target[key].shape == value.shape:
            target[key].copy_(value)
            copied += 1
        else:
            skipped += 1

    if FUSION_FIRST_LAYER in source and FUSION_FIRST_LAYER in target:
        source_weight = source[FUSION_FIRST_LAYER]
        target_weight = target[FUSION_FIRST_LAYER]
        width = source_weight.shape[1]
        target_weight[:, :width].copy_(source_weight)
        target_weight[:, width:].zero_()
        copied += 1
    else:
        skipped += 1

    model.policy.load_state_dict(target)
    return {"copied": copied, "skipped": skipped}

"""Small, dependency-free helpers for aggregating evaluation episode rows.

These mirrors of the evaluator's metric definitions are useful for tests,
notebooks and post-processing scripts that should not import MetaDrive or
Panda3D just to compute a success rate.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any, Iterable, Mapping, Optional, Sequence

TERMINATION_METRIC_KEYS = (
    "success",
    "collision",
    "out_of_road",
    "route_completion",
)


def _finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def mean_std(values: Iterable[Any]) -> dict[str, Any]:
    """Return mean/std/min/max of the finite numeric values in ``values``."""
    clean = [number for value in values if (number := _finite_float(value)) is not None]
    if not clean:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {
        "mean": statistics.fmean(clean),
        "std": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
        "n": len(clean),
    }


def rate(
    rows: Sequence[Mapping[str, Any]],
    key: str,
) -> tuple[Optional[float], int]:
    """Return (fraction true, number available) for a boolean row field."""
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None, 0
    return sum(1 for value in values if value) / len(values), len(values)


def summarize_episodes(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate episode rows using the same fields as evaluate_ppo."""
    success_rate, success_n = rate(rows, "success")
    collision_rate, collision_n = rate(rows, "collision")
    out_of_road_rate, out_of_road_n = rate(rows, "out_of_road")
    reasons = Counter(
        row.get("termination_reason") or "unknown" for row in rows
    )
    unavailable = [
        key
        for key in TERMINATION_METRIC_KEYS
        if all(row.get(key) is None for row in rows)
    ]
    episodes_with_unavailable = sum(
        1
        for row in rows
        if any(row.get(key) is None for key in TERMINATION_METRIC_KEYS)
        or row.get("termination_reason") in (None, "unknown")
    )
    return {
        "episode_reward": mean_std(row.get("episode_reward") for row in rows),
        "episode_length": mean_std(row.get("episode_length") for row in rows),
        "mean_speed_mps": mean_std(row.get("mean_speed_mps") for row in rows),
        "max_speed_mps": mean_std(row.get("max_speed_mps") for row in rows),
        "route_completion": mean_std(
            row.get("route_completion") for row in rows
        ),
        "success_rate": success_rate,
        "success_available_episodes": success_n,
        "collision_rate": collision_rate,
        "collision_available_episodes": collision_n,
        "out_of_road_rate": out_of_road_rate,
        "out_of_road_available_episodes": out_of_road_n,
        "termination_reason_counts": dict(reasons),
        "valid_episodes": sum(
            1 for row in rows if (_finite_float(row.get("episode_length")) or 0) > 0
        ),
        "episodes_with_unavailable_metrics": episodes_with_unavailable,
        "unavailable_metrics": unavailable,
    }

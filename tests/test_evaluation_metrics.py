"""Tests for the dependency-free evaluation metric helpers."""

from __future__ import annotations

from evaluation.metrics import mean_std, rate, summarize_episodes


def test_mean_std_ignores_none_nan_and_bool():
    result = mean_std([1.0, None, float("nan"), 3.0, True])
    assert result["n"] == 2
    assert result["mean"] == 2.0
    assert result["min"] == 1.0
    assert result["max"] == 3.0


def test_mean_std_empty_returns_nulls():
    assert mean_std([]) == {
        "mean": None,
        "std": None,
        "min": None,
        "max": None,
        "n": 0,
    }


def test_rate_uses_available_episodes_only():
    rows = [
        {"success": True},
        {"success": False},
        {"success": None},
    ]
    value, count = rate(rows, "success")
    assert value == 0.5
    assert count == 2


def test_summarize_episodes_matches_evaluator_shape():
    rows = [
        {
            "episode_reward": 10.0,
            "episode_length": 10,
            "mean_speed_mps": 5.0,
            "max_speed_mps": 6.0,
            "success": True,
            "collision": False,
            "out_of_road": False,
            "route_completion": 1.0,
            "termination_reason": "success",
        },
        {
            "episode_reward": 0.0,
            "episode_length": 20,
            "mean_speed_mps": 3.0,
            "max_speed_mps": 4.0,
            "success": False,
            "collision": True,
            "out_of_road": False,
            "route_completion": 0.5,
            "termination_reason": "collision",
        },
    ]
    summary = summarize_episodes(rows)

    assert summary["success_rate"] == 0.5
    assert summary["collision_rate"] == 0.5
    assert summary["out_of_road_rate"] == 0.0
    assert summary["route_completion"]["mean"] == 0.75
    assert summary["valid_episodes"] == 2
    assert summary["termination_reason_counts"] == {
        "success": 1,
        "collision": 1,
    }
    assert summary["unavailable_metrics"] == []

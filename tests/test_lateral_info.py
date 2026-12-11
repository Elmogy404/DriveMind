"""Tests for the reward-v2 lane-offset source."""

from __future__ import annotations

from types import SimpleNamespace

from environments.metadrive_env import DriveMindEnv


class _Lane:
    def __init__(self, lateral, width=3.5):
        self.lateral = lateral
        self.width = width

    def local_coordinates(self, _position):
        return 0.0, self.lateral


def _vehicle(lateral_by_lane, lane_number=None):
    lanes = [_Lane(lateral) for lateral in lateral_by_lane]
    fields = {
        "navigation": SimpleNamespace(current_ref_lanes=lanes),
        "position": (0.0, 0.0),
    }
    if lane_number is not None:
        fields["lane_index"] = ("A", "B", lane_number)
    return SimpleNamespace(**fields)


def test_uses_ego_lane_offset_not_first_lane():
    vehicle = _vehicle([3.5, 0.0, -1.25], lane_number=2)

    lateral, width = DriveMindEnv._lateral_info(vehicle)

    assert lateral == -1.25
    assert width == 3.5


def test_clamps_ego_lane_to_available_lanes():
    vehicle = _vehicle([3.5, 0.0, -1.25], lane_number=9)

    lateral, width = DriveMindEnv._lateral_info(vehicle)

    assert lateral == -1.25
    assert width == 3.5


def test_missing_lane_number_falls_back_to_first_lane():
    vehicle = _vehicle([3.5, 0.0, -1.25])

    lateral, width = DriveMindEnv._lateral_info(vehicle)

    assert lateral == 3.5
    assert width == 3.5


def test_invalid_navigation_returns_none():
    vehicle = SimpleNamespace(
        navigation=SimpleNamespace(current_ref_lanes=[]),
        position=(0.0, 0.0),
    )

    assert DriveMindEnv._lateral_info(vehicle) == (None, None)

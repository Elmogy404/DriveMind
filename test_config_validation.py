"""Tests for DriveMindEnv configuration validation.

Most tests are pure unit tests of ``_validate_config`` and its helpers: they do
not start a simulator. The constructor tests replace ``MetaDriveEnv`` with a
dummy. A few integration tests start real MetaDrive; they are skipped
automatically when panda3d (MetaDrive's renderer) is not installed.

Run from the repository root:  python -m pytest tests/test_config_validation.py -v
"""

from __future__ import annotations

import copy
import importlib.util
import math

import numpy as np
import pytest

from environments import metadrive_env as mde
from environments.metadrive_env import (
    DriveMindEnv,
    RGBCamera,
    _merge_config,
    _validate_config,
)
from environments.telemetry import TelemetryError, dt_from_config

requires_metadrive = pytest.mark.skipif(
    importlib.util.find_spec("panda3d") is None,
    reason="real MetaDrive (panda3d) is not installed",
)


def make_config(**overrides):
    """Valid merged config with top-level overrides (no validation)."""
    return _merge_config(overrides or None)


def invalid(key, value):
    cfg = make_config()
    cfg[key] = value
    return cfg


class _NotACamera:
    pass


class _CustomRGBCamera(RGBCamera):
    pass


class _DummyMetaDriveEnv:
    """Stands in for MetaDriveEnv so constructor tests never start a simulator."""

    instances = 0

    def __init__(self, config):
        type(self).instances += 1
        self.config = config

    def close(self):
        pass


@pytest.fixture
def dummy_metadrive(monkeypatch):
    _DummyMetaDriveEnv.instances = 0
    monkeypatch.setattr(mde, "MetaDriveEnv", _DummyMetaDriveEnv)
    return _DummyMetaDriveEnv


# ----------------------------------------------------------------- valid configs
class TestValidConfigs:
    def test_default_config(self):
        _validate_config(make_config())

    @pytest.mark.parametrize("num_scenarios,start_seed", [(1, 0), (10, 4), (100, 1000)])
    def test_scenarios_and_seed(self, num_scenarios, start_seed):
        _validate_config(make_config(num_scenarios=num_scenarios, start_seed=start_seed))

    @pytest.mark.parametrize("stack_size", [1, 2, 3, 8])
    def test_frame_stack(self, stack_size):
        _validate_config(make_config(stack_size=stack_size))

    @pytest.mark.parametrize("horizon", [1, 250, 1000, 5000])
    def test_horizon(self, horizon):
        _validate_config(make_config(horizon=horizon))

    def test_signed_step_reward_coefficients(self):
        _validate_config(make_config(driving_reward=-1.0, speed_reward=-0.5))
        _validate_config(make_config(driving_reward=0, speed_reward=0))

    def test_terminal_rewards_may_be_zero_or_large(self):
        _validate_config(
            make_config(
                success_reward=0.0,
                out_of_road_penalty=0,
                crash_vehicle_penalty=100.0,
                crash_object_penalty=2.5,
                crash_sidewalk_penalty=1,
            )
        )

    @pytest.mark.parametrize("density", [0, 0.0, 0.05, 0.5, 1, 1.0])
    def test_traffic_density(self, density):
        _validate_config(make_config(traffic_density=density))

    def test_flags_may_be_changed_when_not_invariants(self):
        _validate_config(
            make_config(
                use_lateral_reward=True,
                truncate_as_terminate=True,
                out_of_route_done=True,
                out_of_road_done=False,
                on_continuous_line_done=False,
                on_broken_line_done=True,
                crash_vehicle_done=False,
                crash_object_done=False,
                crash_human_done=False,
            )
        )

    def test_numpy_scalars_are_accepted(self):
        _validate_config(
            make_config(num_scenarios=np.int64(5), start_seed=np.int32(3), traffic_density=np.float32(0.25))
        )

    def test_nested_sensor_override_changes_resolution_only(self):
        cfg = _merge_config({"sensors": {"rgb_camera": (RGBCamera, 64, 48)}})
        _validate_config(cfg)
        assert cfg["sensors"]["rgb_camera"] == (RGBCamera, 64, 48)
        assert cfg["vehicle_config"]["image_source"] == "rgb_camera"

    def test_nested_override_keeps_other_vehicle_config_keys(self):
        cfg = _merge_config({"vehicle_config": {"show_lidar": False}})
        _validate_config(cfg)
        assert cfg["vehicle_config"]["image_source"] == "rgb_camera"
        assert cfg["vehicle_config"]["show_lidar"] is False

    def test_custom_sensor_name_as_image_source(self):
        cfg = _merge_config(
            {
                "sensors": {"front_cam": (RGBCamera, 128, 96)},
                "vehicle_config": {"image_source": "front_cam"},
            }
        )
        _validate_config(cfg)

    def test_rgb_camera_subclass_is_accepted(self):
        cfg = _merge_config({"sensors": {"rgb_camera": (_CustomRGBCamera, 84, 84)}})
        _validate_config(cfg)

    def test_non_square_and_non_84_resolutions(self):
        for width, height in [(1, 1), (32, 32), (200, 100), (84, 120)]:
            _validate_config(_merge_config({"sensors": {"rgb_camera": (RGBCamera, width, height)}}))

    def test_sensor_given_as_list_is_accepted(self):
        _validate_config(_merge_config({"sensors": {"rgb_camera": [RGBCamera, 84, 84]}}))

    def test_explicit_valid_timing(self):
        _validate_config(make_config(physics_world_step_size=0.01, decision_repeat=10))
        _validate_config(make_config(physics_world_step_size=0.02, decision_repeat=np.int64(5)))

    def test_explicit_single_agent_flags_false_are_valid(self):
        _validate_config(make_config(is_multi_agent=False, discrete_action=False))


# -------------------------------------------------------- merge / no-mutation
class TestMergeAndImmutability:
    def test_validation_does_not_mutate_config(self):
        cfg = make_config()
        snapshot = copy.deepcopy(cfg)
        _validate_config(cfg)
        assert cfg == snapshot

    def test_failed_validation_does_not_mutate_config(self):
        cfg = invalid("num_scenarios", 0)
        snapshot = copy.deepcopy(cfg)
        with pytest.raises(ValueError):
            _validate_config(cfg)
        assert cfg == snapshot

    def test_defaults_are_not_shared_between_merges(self):
        a = _merge_config(None)
        a["sensors"]["rgb_camera"] = (RGBCamera, 1, 1)
        a["vehicle_config"]["image_source"] = "x"
        b = _merge_config(None)
        assert b["sensors"]["rgb_camera"] == (RGBCamera, 84, 84)
        assert b["vehicle_config"]["image_source"] == "rgb_camera"

    def test_merge_does_not_mutate_overrides(self):
        overrides = {"sensors": {"rgb_camera": (RGBCamera, 64, 64)}, "stack_size": 2}
        snapshot = copy.deepcopy(overrides)
        _merge_config(overrides)
        assert overrides == snapshot


# ------------------------------------------------------------------- booleans
ALL_BOOL_KEYS = list(mde._BOOL_KEYS)
BAD_BOOL_VALUES = [0, 1, "true", "false", "True", None, 1.0, [], np.bool_(True)]


class TestBooleanValidation:
    @pytest.mark.parametrize(
        "key,value",
        [
            ("image_observation", False),
            ("norm_pixel", False),
            ("image_on_cuda", True),
            ("use_render", True),
            ("show_interface", True),
        ],
    )
    def test_driveMind_invariants(self, key, value):
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, value))

    @pytest.mark.parametrize("key", ALL_BOOL_KEYS)
    @pytest.mark.parametrize("value", BAD_BOOL_VALUES, ids=repr)
    def test_non_bool_values_are_rejected(self, key, value):
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, value))

    @pytest.mark.parametrize("key", ALL_BOOL_KEYS)
    def test_missing_bool_key_is_rejected(self, key):
        cfg = make_config()
        del cfg[key]
        with pytest.raises(ValueError, match=key):
            _validate_config(cfg)

    def test_error_message_contains_value_and_type(self):
        with pytest.raises(ValueError, match=r"'norm_pixel'.*1 \(int\)"):
            _validate_config(invalid("norm_pixel", 1))

    @pytest.mark.parametrize("key", ["is_multi_agent", "discrete_action"])
    def test_single_agent_continuous_keys_must_be_false_if_given(self, key):
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, True))
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, 0))


# ------------------------------------------------------------------- integers
INT_KEYS = ["num_scenarios", "start_seed", "stack_size", "horizon"]
BAD_INT_TYPES = [True, False, 1.0, 2.5, "1", None, [1]]


class TestIntegerValidation:
    @pytest.mark.parametrize("key", INT_KEYS)
    @pytest.mark.parametrize("value", BAD_INT_TYPES, ids=repr)
    def test_wrong_types_are_rejected(self, key, value):
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, value))

    @pytest.mark.parametrize(
        "key,value",
        [
            ("num_scenarios", 0),
            ("num_scenarios", -1),
            ("start_seed", -1),
            ("stack_size", 0),
            ("stack_size", -3),
            ("horizon", 0),
            ("horizon", -5),
        ],
    )
    def test_below_minimum_is_rejected(self, key, value):
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, value))

    def test_start_seed_zero_is_valid(self):
        _validate_config(make_config(start_seed=0))

    def test_horizon_none_is_rejected(self):
        # MetaDrive allows None (no limit); DriveMind requires a finite episode length.
        with pytest.raises(ValueError, match="horizon"):
            _validate_config(invalid("horizon", None))


# -------------------------------------------------------------------- numerics
BAD_REAL_VALUES = [float("nan"), float("inf"), float("-inf"), True, False, "1.0", None, [1.0]]
NON_FINITE = [float("nan"), float("inf"), float("-inf")]


class TestNumericValidation:
    @pytest.mark.parametrize("value", BAD_REAL_VALUES + [-0.1, 1.01, 5], ids=repr)
    def test_traffic_density_invalid(self, value):
        with pytest.raises(ValueError, match="traffic_density"):
            _validate_config(invalid("traffic_density", value))

    @pytest.mark.parametrize("key", list(mde._NON_NEGATIVE_REWARD_KEYS) + list(mde._SIGNED_REWARD_KEYS))
    @pytest.mark.parametrize("value", BAD_REAL_VALUES, ids=repr)
    def test_reward_values_must_be_finite_reals(self, key, value):
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, value))

    @pytest.mark.parametrize("key", mde._NON_NEGATIVE_REWARD_KEYS)
    @pytest.mark.parametrize("value", [-0.001, -1, -10.0], ids=repr)
    def test_terminal_rewards_and_penalties_must_be_non_negative(self, key, value):
        with pytest.raises(ValueError, match=key):
            _validate_config(invalid(key, value))

    @pytest.mark.parametrize("key", mde._SIGNED_REWARD_KEYS)
    @pytest.mark.parametrize("value", [-1.0, -0.1, 0.0, 2.0])
    def test_step_reward_coefficients_may_be_signed(self, key, value):
        _validate_config(invalid(key, value))

    def test_huge_int_is_not_treated_as_finite(self):
        with pytest.raises(ValueError, match="success_reward"):
            _validate_config(invalid("success_reward", 10**400))

    def test_validation_does_not_cast_values(self):
        cfg = make_config(traffic_density=np.float32(0.25), driving_reward=2)
        _validate_config(cfg)
        assert isinstance(cfg["traffic_density"], np.float32)
        assert isinstance(cfg["driving_reward"], int)


# ---------------------------------------------------------------------- camera
class TestCameraValidation:
    def test_missing_sensors(self):
        cfg = make_config()
        del cfg["sensors"]
        with pytest.raises(ValueError, match="sensors"):
            _validate_config(cfg)

    @pytest.mark.parametrize("value", [None, [], "rgb_camera", 3], ids=repr)
    def test_sensors_must_be_a_mapping(self, value):
        with pytest.raises(ValueError, match="sensors"):
            _validate_config(invalid("sensors", value))

    def test_missing_rgb_camera_entry(self):
        cfg = make_config()
        del cfg["sensors"]["rgb_camera"]
        with pytest.raises(ValueError, match="image_source"):
            _validate_config(cfg)

    def test_missing_vehicle_config(self):
        cfg = make_config()
        del cfg["vehicle_config"]
        with pytest.raises(ValueError, match="vehicle_config"):
            _validate_config(cfg)

    @pytest.mark.parametrize("bad_cls", [_NotACamera, "MainCamera", None, _NotACamera(), 7], ids=repr)
    def test_wrong_sensor_class(self, bad_cls):
        cfg = make_config()
        cfg["sensors"]["rgb_camera"] = (bad_cls, 84, 84)
        with pytest.raises(ValueError, match="RGBCamera"):
            _validate_config(cfg)

    @pytest.mark.parametrize("bad", [0, -1, 84.0, 1.5, True, "84", None], ids=repr)
    @pytest.mark.parametrize("which", ["width", "height"])
    def test_invalid_dimensions(self, which, bad):
        cfg = make_config()
        width, height = (bad, 84) if which == "width" else (84, bad)
        cfg["sensors"]["rgb_camera"] = (RGBCamera, width, height)
        with pytest.raises(ValueError, match=which):
            _validate_config(cfg)

    @pytest.mark.parametrize(
        "spec", [(RGBCamera,), (RGBCamera, 84), (RGBCamera, 84, 84, 1), RGBCamera, None], ids=repr
    )
    def test_sensor_entry_must_have_three_items(self, spec):
        cfg = make_config()
        cfg["sensors"]["rgb_camera"] = spec
        with pytest.raises(ValueError, match="rgb_camera"):
            _validate_config(cfg)

    @pytest.mark.parametrize("source", [None, 123, "", "does_not_exist", ["rgb_camera"]], ids=repr)
    def test_invalid_image_source(self, source):
        cfg = make_config()
        cfg["vehicle_config"]["image_source"] = source
        with pytest.raises(ValueError, match="image_source"):
            _validate_config(cfg)

    def test_image_source_pointing_to_non_rgb_sensor(self):
        cfg = make_config()
        cfg["sensors"]["depth"] = (_NotACamera, 84, 84)
        cfg["vehicle_config"]["image_source"] = "depth"
        with pytest.raises(ValueError, match="RGBCamera"):
            _validate_config(cfg)


# -------------------------------------------------------------------- timestep
class TestTimestepValidation:
    @pytest.mark.parametrize("value", [0, 0.0, -0.02, float("nan"), float("inf"), True, "0.02", None], ids=repr)
    def test_invalid_physics_step(self, value):
        with pytest.raises(ValueError, match="physics_world_step_size"):
            _validate_config(invalid("physics_world_step_size", value))

    @pytest.mark.parametrize("value", [0, -1, 5.0, True, "5", None, float("nan")], ids=repr)
    def test_invalid_decision_repeat(self, value):
        with pytest.raises(ValueError, match="decision_repeat"):
            _validate_config(invalid("decision_repeat", value))

    def test_overflowing_dt_is_rejected(self):
        cfg = make_config(physics_world_step_size=1e308, decision_repeat=10)
        with pytest.raises(ValueError, match="timestep"):
            _validate_config(cfg)

    def test_dt_helper_defaults_and_overflow(self):
        assert dt_from_config({}) == pytest.approx(0.1)
        assert dt_from_config({"physics_world_step_size": 0.01, "decision_repeat": 4}) == pytest.approx(0.04)
        with pytest.raises(TelemetryError):
            dt_from_config({"physics_world_step_size": 1e308, "decision_repeat": 10})
        assert issubclass(TelemetryError, ValueError)
        assert math.isfinite(dt_from_config({}))


# ----------------------------------------------- constructor (no simulator used)
class TestConstructorWithDummySimulator:
    def test_invalid_config_is_rejected_before_creating_simulator(self, dummy_metadrive):
        with pytest.raises(ValueError, match="num_scenarios"):
            DriveMindEnv({"num_scenarios": 0})
        assert dummy_metadrive.instances == 0

    def test_default_config_constructs_with_expected_spaces(self, dummy_metadrive):
        env = DriveMindEnv()
        try:
            assert dummy_metadrive.instances == 1
            assert set(env.observation_space.spaces) == {"image", "telemetry"}
            assert env.observation_space["image"].shape == (84, 84, 3, 3)
            assert env.observation_space["image"].dtype == np.float32
            assert env.observation_space["telemetry"].shape == (6,)
            assert env.action_space.shape == (2,)
            assert env.action_space.dtype == np.float32
            assert np.all(env.action_space.low == -1.0) and np.all(env.action_space.high == 1.0)
            assert env.dt == pytest.approx(0.1)
        finally:
            env.close()

    def test_custom_camera_and_stack_define_image_space(self, dummy_metadrive):
        env = DriveMindEnv({"sensors": {"rgb_camera": (RGBCamera, 64, 48)}, "stack_size": 2})
        try:
            assert env.observation_space["image"].shape == (48, 64, 3, 2)
        finally:
            env.close()

    @pytest.mark.parametrize("bad", [-1, 5, 1.0, True, "0"], ids=repr)
    def test_scenario_index_validation_is_unchanged(self, dummy_metadrive, bad):
        with pytest.raises(ValueError, match="scenario_index"):
            DriveMindEnv({"num_scenarios": 5}, scenario_index=bad)

    @pytest.mark.parametrize("index", [0, 2, 4])
    def test_valid_scenario_index(self, dummy_metadrive, index):
        env = DriveMindEnv({"num_scenarios": 5}, scenario_index=index)
        env.close()

    def test_user_config_is_not_mutated_by_constructor(self, dummy_metadrive):
        user_cfg = {"sensors": {"rgb_camera": (RGBCamera, 64, 64)}, "stack_size": 2}
        snapshot = copy.deepcopy(user_cfg)
        DriveMindEnv(user_cfg).close()
        assert user_cfg == snapshot

    def test_simulator_receives_a_copy_of_the_config(self, dummy_metadrive):
        env = DriveMindEnv()
        try:
            env._env.config["stack_size"] = 99
            assert env.config["stack_size"] == 3
        finally:
            env.close()


# ----------------------------------- integration tests (real MetaDrive required)
def _check_episode(config, expected_image_shape, n_steps=3):
    env = DriveMindEnv(config)
    try:
        obs, info = env.reset(seed=0)
        for step in range(n_steps + 1):
            assert set(obs) == {"image", "telemetry"}
            assert obs["image"].shape == expected_image_shape
            assert obs["image"].dtype == np.float32
            assert obs["image"].min() >= 0.0 and obs["image"].max() <= 1.0
            assert obs["telemetry"].shape == (6,) and obs["telemetry"].dtype == np.float32
            assert env.observation_space.contains(obs)
            if step == n_steps:
                break
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert isinstance(reward, float) and isinstance(terminated, bool) and isinstance(truncated, bool)
            if terminated or truncated:
                obs, info = env.reset()
        assert env.action_space.shape == (2,) and env.action_space.dtype == np.float32
        assert np.all(env.action_space.low == -1.0) and np.all(env.action_space.high == 1.0)
    finally:
        env.close()


@requires_metadrive
class TestIntegrationWithRealMetaDrive:
    def test_default_config_regression(self):
        _check_episode(None, (84, 84, 3, 3))

    def test_custom_frame_stack(self):
        _check_episode({"stack_size": 2}, (84, 84, 3, 2))

    def test_custom_camera_resolution(self):
        _check_episode({"sensors": {"rgb_camera": (RGBCamera, 64, 48)}}, (48, 64, 3, 3))

    def test_custom_rewards_and_horizon_are_accepted_by_metadrive(self):
        _check_episode(
            {"horizon": 50, "driving_reward": -0.5, "speed_reward": 0.0, "crash_vehicle_penalty": 2.0},
            (84, 84, 3, 3),
        )

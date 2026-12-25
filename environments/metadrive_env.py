"""DriveMindEnv: Gymnasium wrapper around MetaDriveEnv.

The default observation is the legacy RGB + 6 telemetry contract.  Passing
``navigation_observation=True`` switches to the v2 contract (RGB + 4 telemetry
values + three local route waypoints) without changing the default behavior.

Seed semantics (three different things, kept separate on purpose):

1. Gymnasium RNG seed  -> ``reset(seed=...)``. Seeds ONLY this wrapper's own RNG
   (``self.np_random``). It is never forwarded to MetaDrive, so any integer is fine.
2. Scenario index      -> ``scenario_index`` (constructor) or
   ``reset(options={"scenario_index": k})``, with 0 <= k < num_scenarios.
   If not given, the wrapper draws an index from its Gymnasium RNG, so scenario
   order is reproducible after ``reset(seed=...)``.
3. MetaDrive seed      -> what MetaDrive's own ``reset(seed=...)`` receives.
   ASSUMPTION (verify locally): it is an ABSOLUTE scenario seed that must lie in
   [start_seed, start_seed + num_scenarios). The wrapper always sends
   ``start_seed + scenario_index``. This mapping lives in one method:
   ``_metadrive_seed_for_index``.

Terminated/truncated are preserved separately; reward and info come from MetaDrive.
Stepping after an episode ended (without reset) raises RuntimeError.
"""

from __future__ import annotations

import copy
import math
import numbers
import warnings
from typing import Any, Mapping, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Select the GL driver before MetaDrive/Panda3D opens a graphics context.
from .graphics import configure_graphics_environment, configure_panda3d_graphics

configure_graphics_environment()

from metadrive.component.sensors.lidar import Lidar
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs.metadrive_env import MetaDriveEnv

# MetaDrive loads its hard-coded PRC defaults (including 8x MSAA) during the
# import above; apply DriveMind's override afterwards, before any engine exists.
configure_panda3d_graphics()

from .expert_observation import (
    EXPERT_LIDAR_DISTANCE_M,
    EXPERT_LIDAR_NUM_LASERS,
    EXPERT_LIDAR_NUM_OTHERS,
    EXPERT_OBSERVATION_DIM,
    correct_expert_observation,
)
from .navigation import DEFAULT_WAYPOINT_SCALE_M
from .observation import ObservationBuilder, image_shape_from_config
from .reward import RewardV2, RewardV2Config
from .reward_v3 import RewardV3, RewardV3Config
from .rl_observation import extract_traffic_light
from .telemetry import dt_from_config


def _default_metadrive_config() -> dict:
    """Fresh copy of the tested default config (never shared between instances)."""
    return {
        "use_render": False,
        "image_observation": True,
        "image_on_cuda": False,
        "num_scenarios": 1,
        "start_seed": 4,
        "traffic_density": 0.1,
        "map_region_size": 2048,
        "stack_size": 3,
        "norm_pixel": False,
        "sensors": {"rgb_camera": (RGBCamera, 84, 84)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "show_interface": False,
        # Reward configuration. These differ from the MetaDrive defaults on
        # purpose: the default balance let PPO collapse to standing still,
        # because a stationary car earns zero instead of risking the -5
        # out-of-road terminal penalty. Progress and speed are therefore worth
        # more, the out-of-road penalty is gentler, and finishing is rewarded
        # more strongly. Lane keeping is enabled so progress is only fully
        # rewarded while the car stays near the lane center.
        "success_reward": 50.0,
        "out_of_road_penalty": 2.0,
        "crash_vehicle_penalty": 5.0,
        "crash_object_penalty": 5.0,
        "crash_sidewalk_penalty": 0.0,
        "driving_reward": 2.0,
        "speed_reward": 0.2,
        "use_lateral_reward": True,
        # Termination configuration (MetaDrive 0.4.3 defaults)
        "horizon": 1000,
        "truncate_as_terminate": False,
        "out_of_route_done": False,
        "out_of_road_done": True,
        "on_continuous_line_done": True,
        "on_broken_line_done": False,
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "crash_human_done": True,
    }


def _merge_into(target: dict, overrides: Mapping[str, Any]) -> None:
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _merge_into(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _merge_config(overrides: Optional[Mapping[str, Any]]) -> dict:
    """Defaults + overrides, merged recursively into a new dict (inputs untouched).

    Note: nested dicts merge key by key, so overriding ``sensors`` ADDS to the
    default ``rgb_camera`` entry unless you replace that same key.
    """
    merged = _default_metadrive_config()
    if overrides:
        _merge_into(merged, overrides)
    return merged


# ---------------------------------------------------------------------------
# Configuration validation
#
# Rules were checked against the MetaDrive 0.4.3 source (tag MetaDrive-0.4.3);
# the reason for each non-obvious rule is given next to it. Validation never
# casts or modifies the config: it either passes or raises ValueError naming the
# exact key and the offending value.
# ---------------------------------------------------------------------------

#: Keys that must be real ``bool`` objects (0/1, "true", None, ... are rejected).
_BOOL_KEYS = (
    "image_observation",
    "norm_pixel",
    "image_on_cuda",
    "use_render",
    "show_interface",
    "use_lateral_reward",
    "truncate_as_terminate",
    "out_of_route_done",
    "out_of_road_done",
    "on_continuous_line_done",
    "on_broken_line_done",
    "crash_vehicle_done",
    "crash_object_done",
    "crash_human_done",
)

#: DriveMind invariants: key -> (required value, reason).
_REQUIRED_BOOLS = {
    "image_observation": (
        True,
        "the policy consumes RGB images; with False and use_render=False MetaDrive "
        "also drops all camera sensors",
    ),
    "norm_pixel": (False, "images are stored as uint8 in [0, 255] to reduce memory usage"),
    "image_on_cuda": (False, "images must be numpy arrays"),
    "use_render": (False, "training is headless"),
    "show_interface": (False, "training is headless"),
}

#: Integer settings -> minimum allowed value.
_INT_MINIMUMS = {
    "num_scenarios": 1,
    "start_seed": 0,
    "stack_size": 1,
    "horizon": 1,
}

#: Terminal rewards / penalties. MetaDrive applies penalties as ``-penalty``,
#: so a negative penalty would silently become a bonus.
_NON_NEGATIVE_REWARD_KEYS = (
    "success_reward",
    "out_of_road_penalty",
    "crash_vehicle_penalty",
    "crash_object_penalty",
    "crash_sidewalk_penalty",
)

#: Per-step reward coefficients. Signed values can be legitimate experiments.
_SIGNED_REWARD_KEYS = ("driving_reward", "speed_reward")


def _describe(value: Any) -> str:
    return f"{value!r} ({type(value).__name__})"


def _require_int(config: Mapping[str, Any], key: str, minimum: int) -> int:
    """Return config[key] if it is an integer >= minimum (bool/float/str rejected)."""
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Config '{key}' must be an integer, got {_describe(value)}")
    if value < minimum:
        raise ValueError(f"Config '{key}' must be >= {minimum}, got {value!r}")
    return int(value)


def _require_bool(
    config: Mapping[str, Any],
    key: str,
    expected: Optional[bool] = None,
    reason: str = "",
) -> bool:
    """Return config[key] if it is a real bool (and equals ``expected`` when given)."""
    value = config.get(key)
    if not isinstance(value, bool):
        raise ValueError(
            f"Config '{key}' must be a bool (True/False), got {_describe(value)}"
        )
    if expected is not None and value is not expected:
        raise ValueError(
            f"Config '{key}' must be {expected} for DriveMindEnv ({reason}), got {value!r}"
        )
    return value


def _require_real(
    config: Mapping[str, Any],
    key: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    positive: bool = False,
) -> float:
    """Return config[key] as float if it is a finite real number within the bounds.

    The returned float is for checking only; the config itself is never modified.
    """
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Config '{key}' must be a real number, got {_describe(value)}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"Config '{key}' is too large to be a finite float: {value!r}") from exc
    if not np.isfinite(number):
        raise ValueError(f"Config '{key}' must be finite, got {value!r}")
    if positive and number <= 0.0:
        raise ValueError(f"Config '{key}' must be > 0, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"Config '{key}' must be >= {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        raise ValueError(f"Config '{key}' must be <= {maximum}, got {value!r}")
    return number


def _validate_camera_config(config: Mapping[str, Any]) -> None:
    """The configured image source must be an RGB camera with a valid resolution.

    MetaDrive sensor entries are ``(SensorClass, width, height)``; the exact
    length matters because the entry is unpacked as constructor arguments.
    The observation is ``(height, width, channels, stack_size)``; any positive
    width/height is supported by this wrapper, so 84 x 84 is not enforced.
    """
    sensors = config.get("sensors")
    if not isinstance(sensors, Mapping):
        raise ValueError(f"Config 'sensors' must be a mapping, got {_describe(sensors)}")
    vehicle_config = config.get("vehicle_config")
    if not isinstance(vehicle_config, Mapping):
        raise ValueError(
            f"Config 'vehicle_config' must be a mapping, got {_describe(vehicle_config)}"
        )

    source = vehicle_config.get("image_source")
    if not isinstance(source, str) or source not in sensors:
        raise ValueError(
            f"Config 'vehicle_config.image_source'={source!r} must name an entry of "
            f"'sensors' (available: {sorted(map(str, sensors))})"
        )

    spec = sensors[source]
    if not isinstance(spec, (tuple, list)) or len(spec) != 3:
        raise ValueError(
            f"Config 'sensors[{source!r}]' must be (RGBCamera, width, height), got {spec!r}"
        )
    sensor_cls, width, height = spec
    if not (isinstance(sensor_cls, type) and issubclass(sensor_cls, RGBCamera)):
        raise ValueError(
            f"Config 'sensors[{source!r}]' must use RGBCamera (or a subclass), got {sensor_cls!r}"
        )
    for name, size in (("width", width), ("height", height)):
        if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 1:
            raise ValueError(
                f"Config 'sensors[{source!r}]' {name} must be a positive integer, got {_describe(size)}"
            )


def _validate_timestep_config(config: Mapping[str, Any]) -> None:
    """Explicit timing keys must be well-typed, and the resulting dt valid.

    ``decision_repeat`` must be an int because MetaDrive uses it as a loop count.
    The final dt comes from ``dt_from_config`` (single source of truth); it
    raises for zero, negative, NaN or infinite values.
    """
    if "physics_world_step_size" in config:
        _require_real(config, "physics_world_step_size", positive=True)
    if "decision_repeat" in config:
        _require_int(config, "decision_repeat", 1)
    dt_from_config(config)


def _validate_lidar_state_config(config: Mapping[str, Any]) -> None:
    """Validate the sensor/vehicle configuration used by observation v4.

    ``LidarStateObservation`` needs MetaDrive's lidar sensor and the vehicle's
    240-ray / four-other-vehicle lidar configuration.  The 275-d contract is
    fixed because the released MetaDrive expert weights expect it.
    """
    sensors = config.get("sensors")
    if not isinstance(sensors, Mapping):
        raise ValueError(f"Config 'sensors' must be a mapping, got {_describe(sensors)}")
    if "lidar" not in sensors:
        raise ValueError(
            "Observation v4 requires a 'lidar' entry in Config 'sensors'."
        )

    vehicle_config = config.get("vehicle_config")
    if not isinstance(vehicle_config, Mapping):
        raise ValueError(
            f"Config 'vehicle_config' must be a mapping, got {_describe(vehicle_config)}"
        )
    lidar = vehicle_config.get("lidar")
    if not isinstance(lidar, Mapping):
        raise ValueError(
            f"Config 'vehicle_config.lidar' must be a mapping, got {_describe(lidar)}"
        )
    num_lasers = _require_int(lidar, "num_lasers", 1)
    num_others = _require_int(lidar, "num_others", 0)
    _require_real(lidar, "distance", positive=True)
    if num_lasers != EXPERT_LIDAR_NUM_LASERS or num_others != EXPERT_LIDAR_NUM_OTHERS:
        raise ValueError(
            "Observation v4 requires lidar "
            f"num_lasers={EXPERT_LIDAR_NUM_LASERS}, "
            f"num_others={EXPERT_LIDAR_NUM_OTHERS}; got "
            f"{num_lasers}, {num_others}."
        )


def _validate_config(
    config: Mapping[str, Any],
    *,
    allow_no_camera: bool = False,
) -> None:
    """Validate a merged DriveMind/MetaDrive config. Raises ValueError, never mutates.

    ``allow_no_camera`` is used only by observation v4, where the policy
    consumes MetaDrive's raw lidar/state vector and no RGB camera is created.
    """
    no_camera = (
        allow_no_camera
        and config.get("image_observation") is False
    )
    for key in _BOOL_KEYS:
        if key == "image_observation" and no_camera:
            _require_bool(config, key, None, "")
            continue
        expected, reason = _REQUIRED_BOOLS.get(key, (None, ""))
        _require_bool(config, key, expected, reason)

    for key, minimum in _INT_MINIMUMS.items():
        _require_int(config, key, minimum)

    # MetaDrive 0.4.3 enforces no range. DriveMind restricts it to [0, 1] (a
    # fraction of spawn points): values < -0.01 give a negative slice length in
    # the traffic manager, and values > 1 silently saturate.
    _require_real(config, "traffic_density", minimum=0.0, maximum=1.0)

    for key in _NON_NEGATIVE_REWARD_KEYS:
        _require_real(config, key, minimum=0.0)
    for key in _SIGNED_REWARD_KEYS:
        _require_real(config, key)

    if no_camera:
        _validate_lidar_state_config(config)
    else:
        _validate_camera_config(config)
    _validate_timestep_config(config)

    # The wrapper uses the single-agent API (`env.agent`) and a continuous
    # Box(-1, 1, (2,)) action space; these keys are absent from our defaults,
    # so they are checked only when explicitly supplied.
    for key in ("is_multi_agent", "discrete_action"):
        if key in config:
            _require_bool(config, key, False, "single-agent continuous control only")


class DriveMindEnv(gym.Env):
    """Single-agent MetaDrive env: observation = {"image", "telemetry"}.

    Only one MetaDrive instance can run per process; use SubprocVecEnv for parallelism.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        scenario_index: Optional[int] = None,
        idle_penalty: float = 0.0,
        idle_speed_threshold: float = 1.0,
        route_progress_reward: float = 0.0,
        speed_min_kmh: float = 0.0,
        speed_target_kmh: float = 0.0,
        speed_target_reward: float = 0.0,
        speed_min_penalty: float = 0.0,
        reward_version: str = "legacy",
        reward_config: Optional[RewardV2Config] = None,
        reward_v3_config: Optional[RewardV3Config] = None,
        navigation_observation: bool = False,
        lidar_observation: bool = False,
        lidar_num_lasers: int = 60,
        lidar_distance_m: float = 50.0,
        speed_governor_mps: Optional[float] = None,
        waypoint_scale_m: float = DEFAULT_WAYPOINT_SCALE_M,
        expert_observation: bool = False,
    ) -> None:
        super().__init__()
        self._env = None
        if not isinstance(expert_observation, bool):
            raise ValueError(
                "expert_observation must be a bool, got "
                f"{expert_observation!r}"
            )
        if expert_observation and (navigation_observation or lidar_observation):
            raise ValueError(
                "expert_observation cannot be combined with "
                "navigation_observation or lidar_observation"
            )
        self._expert_observation = expert_observation

        # Observation v4 replaces the camera entirely with MetaDrive's 275-d
        # LidarStateObservation.  Force the fixed sensor/vehicle layout before
        # validation, regardless of camera defaults in _merge_config.
        self._config = _merge_config(config)
        if expert_observation:
            self._config["image_observation"] = False
            self._config["image_on_cuda"] = False
            self._config["sensors"] = {"lidar": (Lidar,)}
            vehicle_config = self._config.setdefault("vehicle_config", {})
            vehicle_config["lidar"] = {
                "num_lasers": EXPERT_LIDAR_NUM_LASERS,
                "distance": EXPERT_LIDAR_DISTANCE_M,
                "num_others": EXPERT_LIDAR_NUM_OTHERS,
                "gaussian_noise": 0.0,
                "dropout_prob": 0.0,
                "add_others_navi": False,
            }
            vehicle_config["side_detector"] = {
                "num_lasers": 0,
                "distance": 50,
            }
            vehicle_config["lane_line_detector"] = {
                "num_lasers": 0,
                "distance": 20,
            }
        _validate_config(
            self._config,
            allow_no_camera=expert_observation,
        )
        self._idle_penalty = self._nonnegative_float(
            "idle_penalty", idle_penalty
        )
        self._idle_speed_threshold = self._nonnegative_float(
            "idle_speed_threshold", idle_speed_threshold
        )
        self._route_progress_reward = self._nonnegative_float(
            "route_progress_reward", route_progress_reward
        )
        self._speed_min_kmh = self._nonnegative_float(
            "speed_min_kmh", speed_min_kmh
        )
        self._speed_target_kmh = self._nonnegative_float(
            "speed_target_kmh", speed_target_kmh
        )
        self._speed_target_reward = self._nonnegative_float(
            "speed_target_reward", speed_target_reward
        )
        self._speed_min_penalty = self._nonnegative_float(
            "speed_min_penalty", speed_min_penalty
        )
        if self._speed_target_kmh and self._speed_target_kmh < self._speed_min_kmh:
            raise ValueError(
                "speed_target_kmh must be >= speed_min_kmh, got "
                f"{self._speed_target_kmh} < {self._speed_min_kmh}"
            )

        if not isinstance(reward_version, str):
            raise ValueError(f"reward_version must be a string, got {reward_version!r}")
        if reward_version not in ("legacy", "v2", "v3"):
            raise ValueError(
                f"reward_version must be 'legacy', 'v2' or 'v3', got {reward_version!r}"
            )
        if not isinstance(navigation_observation, bool):
            raise ValueError(
                "navigation_observation must be a bool, got "
                f"{navigation_observation!r}"
            )
        if not isinstance(lidar_observation, bool):
            raise ValueError(
                f"lidar_observation must be a bool, got {lidar_observation!r}"
            )
        if lidar_observation and not navigation_observation:
            raise ValueError("lidar_observation requires navigation_observation")
        if (
            isinstance(lidar_num_lasers, bool)
            or not isinstance(lidar_num_lasers, numbers.Integral)
            or int(lidar_num_lasers) < 8
        ):
            raise ValueError(
                "lidar_num_lasers must be an integer >= 8, got "
                f"{lidar_num_lasers!r}"
            )
        lidar_distance_m = self._nonnegative_float(
            "lidar_distance_m", lidar_distance_m
        )
        if lidar_distance_m <= 0.0:
            raise ValueError(
                f"lidar_distance_m must be > 0, got {lidar_distance_m!r}"
            )
        self._reward_version = reward_version
        self._reward_v2 = (
            RewardV2(reward_config) if reward_version == "v2" else None
        )
        self._reward_v3 = (
            RewardV3(reward_v3_config) if reward_version == "v3" else None
        )
        self._navigation_observation = navigation_observation
        self._lidar_observation = lidar_observation
        self._lidar_num_lasers = int(lidar_num_lasers)
        self._lidar_distance_m = lidar_distance_m
        if speed_governor_mps is None:
            self._speed_governor_mps = None
        else:
            governor = self._nonnegative_float(
                "speed_governor_mps", speed_governor_mps
            )
            self._speed_governor_mps = governor if governor > 0.0 else None
        self._last_route_completion: Optional[float] = None
        self._prev_steering_action = 0.0
        self._prev_reward_heading: Optional[float] = None
        self._num_scenarios = _require_int(self._config, "num_scenarios", 1)
        self._start_seed = _require_int(self._config, "start_seed", 0)
        self._fixed_scenario_index = (
            None
            if scenario_index is None
            else self._check_scenario_index(scenario_index)
        )
        self._scenario_index: Optional[int] = None
        self._needs_reset = True
        self._action_space_checked = False

        # Verified: Box(-1, 1, (2,), float32), order [steering, throttle_brake].
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self._env = MetaDriveEnv(copy.deepcopy(self._config))
        try:
            self._dt = dt_from_config(getattr(self._env, "config", None), self._config)
            if expert_observation:
                self._obs = None
                self.observation_space = spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(EXPERT_OBSERVATION_DIM,),
                    dtype=np.float32,
                )
            else:
                self._obs = ObservationBuilder(
                    image_shape_from_config(self._config),
                    self._dt,
                    navigation_observation=navigation_observation,
                    lidar_observation=lidar_observation,
                    lidar_num_lasers=self._lidar_num_lasers,
                    lidar_distance_m=self._lidar_distance_m,
                    waypoint_scale_m=waypoint_scale_m,
                )
                self.observation_space = self._obs.observation_space
        except Exception:
            self.close()
            raise

    # ----------------------------------------------------------- public helpers
    @property
    def dt(self) -> float:
        """Agent decision interval in seconds (physics_world_step_size * decision_repeat)."""
        return self._dt

    @property
    def config(self) -> dict:
        """Copy of the merged MetaDrive config used by this env."""
        return copy.deepcopy(self._config)

    @property
    def current_scenario_index(self) -> Optional[int]:
        return self._scenario_index

    @property
    def is_expert_observation(self) -> bool:
        """Whether this environment exposes the 275-d privileged v4 vector."""
        return self._expert_observation

    # -------------------------------------------------------------- Gymnasium API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if self._env is None:
            raise RuntimeError("Environment is closed.")
        self._needs_reset = True
        super().reset(
            seed=seed
        )  # seeds self.np_random only; NOT forwarded to MetaDrive

        index = self._select_scenario_index(options)
        metadrive_seed = self._metadrive_seed_for_index(index)
        raw_obs, info = self._reset_metadrive(metadrive_seed)

        vehicle = self._get_vehicle()
        if self._expert_observation:
            obs = correct_expert_observation(raw_obs)
        else:
            obs = self._obs.reset(
                raw_obs,
                vehicle,
                physics_world=self._physics_world(),
            )
        self._check_action_space_once()

        self._scenario_index = index
        self._needs_reset = False
        self._prev_steering_action = 0.0
        try:
            self._prev_reward_heading = float(vehicle.heading_theta)
        except (AttributeError, TypeError, ValueError):
            self._prev_reward_heading = None
        info = dict(info)
        info["drivemind_scenario_index"] = index
        info["drivemind_metadrive_seed"] = metadrive_seed
        self._last_route_completion = self._route_completion(info)
        return obs, info

    def step(self, action):
        if self._env is None:
            raise RuntimeError("Environment is closed.")
        if self._needs_reset:
            raise RuntimeError(
                "Call reset() before step() (first step, or after terminated/truncated)."
            )

        act = self._validate_action(action)
        if self._speed_governor_mps is not None:
            act = self._apply_speed_governor(act)
        result = self._env.step(act)
        if not (isinstance(result, tuple) and len(result) == 5):
            raise RuntimeError(
                "Expected MetaDrive step() to return (obs, reward, terminated, truncated, info)."
            )
        raw_obs, reward, terminated, truncated, info = result

        vehicle = self._get_vehicle()
        if self._expert_observation:
            obs = correct_expert_observation(raw_obs)
        else:
            obs = self._obs.step(
                raw_obs,
                vehicle,
                commanded_action=act,
                physics_world=self._physics_world(),
            )

        terminated, truncated = bool(terminated), bool(truncated)
        info = dict(info)
        if self._reward_v3 is not None:
            reward = self._step_reward_v3(
                vehicle=vehicle,
                action=act,
                info=info,
                terminated=terminated,
            )
        elif self._reward_v2 is not None:
            reward = self._step_reward_v2(
                vehicle=vehicle,
                action=act,
                info=info,
                terminated=terminated,
            )
        else:
            reward = self._step_reward_legacy(
                vehicle=vehicle,
                info=info,
                raw_reward=float(reward),
            )

        if terminated or truncated:
            self._needs_reset = True
        return obs, float(reward), terminated, truncated, info

    def _step_reward_legacy(
        self,
        *,
        vehicle: Any,
        info: Mapping[str, Any],
        raw_reward: float,
    ) -> float:
        """Original reward shaping, preserved exactly for existing baselines."""
        reward = float(raw_reward)
        speed = float(vehicle.speed)
        speed_kmh = speed * 3.6
        if self._idle_penalty > 0.0 and speed < self._idle_speed_threshold:
            reward -= self._idle_penalty

        # One-sided speed target: penalize slow driving, reward approaching the
        # target, and deliberately do not penalize speeds above the target.
        if self._speed_min_penalty > 0.0 and speed_kmh < self._speed_min_kmh:
            reward -= self._speed_min_penalty
        elif self._speed_target_reward > 0.0 and speed_kmh < self._speed_target_kmh:
            span = self._speed_target_kmh - self._speed_min_kmh
            if span > 0.0:
                fraction = max(
                    0.0,
                    min(1.0, (speed_kmh - self._speed_min_kmh) / span),
                )
                reward += self._speed_target_reward * fraction

        if self._route_progress_reward > 0.0:
            route_now = self._route_completion(info)
            if route_now is not None:
                if self._last_route_completion is not None:
                    progress = route_now - self._last_route_completion
                    if progress > 0.0:
                        reward += self._route_progress_reward * progress
                self._last_route_completion = route_now

        return reward

    def _step_reward_v2(
        self,
        *,
        vehicle: Any,
        action: np.ndarray,
        info: dict[str, Any],
        terminated: bool,
    ) -> float:
        """Compute the component-based v2 reward and expose its components."""
        route_now = self._route_completion(info)
        lateral, lane_width = self._lateral_info(vehicle)
        max_speed_kmh = float(getattr(vehicle, "max_speed_km_h", 80.0) or 80.0)
        steering_delta = abs(float(action[0]) - self._prev_steering_action)
        navigation = getattr(vehicle, "navigation", None)
        total_length_m = getattr(navigation, "total_length", None)

        breakdown = self._reward_v2.compute(
            info=info,
            speed_mps=float(vehicle.speed),
            route_completion=route_now,
            previous_route_completion=self._last_route_completion,
            total_length_m=total_length_m,
            lateral_m=lateral,
            lane_width_m=lane_width,
            steering_delta=steering_delta,
            max_speed_kmh=max_speed_kmh,
            dt=self._dt,
            terminated=terminated,
        )

        self._prev_steering_action = float(action[0])
        if route_now is not None:
            self._last_route_completion = route_now
        info.update(breakdown.as_info())
        return breakdown.total

    def _step_reward_v3(
        self,
        *,
        vehicle: Any,
        action: np.ndarray,
        info: dict[str, Any],
        terminated: bool,
    ) -> float:
        """Compute RewardV3 and expose its component breakdown in info."""
        route_now = self._route_completion(info)
        lateral, lane_width = self._lateral_info(vehicle)
        heading_error = self._heading_error(vehicle)
        max_speed_kmh = float(getattr(vehicle, "max_speed_km_h", 80.0) or 80.0)
        steering_delta = abs(float(action[0]) - self._prev_steering_action)
        navigation = getattr(vehicle, "navigation", None)
        total_length_m = getattr(navigation, "total_length", None)
        traffic_light = extract_traffic_light(self, vehicle)
        red = bool(float(traffic_light[0]) > 0.5)
        violation = bool(
            info.get("red_light_violation")
            or info.get("traffic_light_violation")
        )
        yaw_rate = 0.0
        try:
            heading = float(vehicle.heading_theta)
            if self._prev_reward_heading is not None and math.isfinite(heading):
                delta = (heading - self._prev_reward_heading + math.pi) % (
                    2.0 * math.pi
                ) - math.pi
                yaw_rate = delta / self._dt
            if math.isfinite(heading):
                self._prev_reward_heading = heading
        except (AttributeError, TypeError, ValueError):
            yaw_rate = 0.0
        auxiliary: Mapping[str, Any] = {}
        hook = getattr(self, "_reward_auxiliary", None)
        if callable(hook):
            try:
                value = hook(vehicle)
                if isinstance(value, Mapping):
                    auxiliary = value
            except (AttributeError, IndexError, TypeError, ValueError):
                auxiliary = {}
        breakdown = self._reward_v3.compute(
            info=info,
            speed_mps=float(vehicle.speed),
            route_completion=route_now,
            previous_route_completion=self._last_route_completion,
            total_length_m=total_length_m,
            lateral_m=lateral,
            lane_width_m=lane_width,
            heading_error_rad=heading_error,
            steering_delta=steering_delta,
            yaw_rate_radps=yaw_rate,
            lead_gap_m=auxiliary.get("lead_gap_m"),
            lead_closing_speed_mps=float(
                auxiliary.get("lead_closing_speed_mps") or 0.0
            ),
            traffic_light_red=red,
            traffic_light_violation=violation,
            dt=self._dt,
            terminated=terminated,
        )
        self._prev_steering_action = float(action[0])
        if route_now is not None:
            self._last_route_completion = route_now
        info.update(breakdown.as_info())
        info["traffic_light_red"] = red
        return breakdown.total

    @staticmethod
    def _heading_error(vehicle: Any) -> Optional[float]:
        try:
            lanes = vehicle.navigation.current_ref_lanes
            lane_number = 0
            lane_index = getattr(vehicle, "lane_index", None)
            if isinstance(lane_index, (tuple, list)) and len(lane_index) >= 3:
                lane_number = max(0, int(lane_index[2]))
            lane = lanes[min(lane_number, len(lanes) - 1)]
            long, _lateral = lane.local_coordinates(vehicle.position)
            lane_heading = float(lane.heading_theta_at(float(long) + 1.0))
            error = (float(vehicle.heading_theta) - lane_heading + math.pi) % (
                2.0 * math.pi
            ) - math.pi
            return error if math.isfinite(error) else None
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    @staticmethod
    def _lateral_info(vehicle: Any) -> tuple[Optional[float], Optional[float]]:
        """Return lateral offset from the ego vehicle's lane and its width.

        MetaDrive exposes all lanes of the current road.  Using ``lanes[0]``
        unconditionally would penalize an ego vehicle that starts in lane 1 or
        2 for not being in lane 0, which fights the lane-centred navigation
        waypoints and encourages unnecessary lane changes.  The ego lane number
        is clamped so the lookup still works when the next road has fewer
        lanes.
        """
        try:
            lanes = vehicle.navigation.current_ref_lanes
            lane_number = 0
            lane_index = getattr(vehicle, "lane_index", None)
            if isinstance(lane_index, (tuple, list)) and len(lane_index) >= 3:
                try:
                    lane_number = max(0, int(lane_index[2]))
                except (TypeError, ValueError):
                    lane_number = 0
            lane = lanes[min(lane_number, len(lanes) - 1)]
            _long, lateral = lane.local_coordinates(vehicle.position)
            width = float(lane.width)
        except (AttributeError, IndexError, TypeError, ValueError):
            return None, None
        try:
            lateral = float(lateral)
        except (TypeError, ValueError):
            return None, None
        if not (math.isfinite(lateral) and math.isfinite(width) and width > 0.0):
            return None, None
        return lateral, width

    def close(self) -> None:
        env, self._env = self._env, None
        if env is not None:
            env.close()

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _nonnegative_float(name: str, value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        return number

    @staticmethod
    def _route_completion(info: Mapping[str, Any]) -> Optional[float]:
        try:
            value = float(info.get("route_completion"))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return value

    def _check_scenario_index(self, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f"scenario_index must be an integer, got {value!r}")
        if not 0 <= int(value) < self._num_scenarios:
            raise ValueError(
                f"scenario_index must be in [0, {self._num_scenarios}), got {int(value)}"
            )
        return int(value)

    def _select_scenario_index(self, options: Optional[Mapping[str, Any]]) -> int:
        if options:
            unknown = set(options) - {"scenario_index"}
            if unknown:
                raise ValueError(
                    f"Unsupported reset options: {sorted(unknown)}. Supported: 'scenario_index'."
                )
            if options.get("scenario_index") is not None:
                return self._check_scenario_index(options["scenario_index"])
        if self._fixed_scenario_index is not None:
            return self._fixed_scenario_index
        return int(self.np_random.integers(0, self._num_scenarios))

    def _metadrive_seed_for_index(self, index: int) -> int:
        """ASSUMPTION: MetaDrive's reset(seed) is an absolute seed in
        [start_seed, start_seed + num_scenarios). Change only here if local tests disagree.
        """
        return self._start_seed + index

    def _reset_metadrive(self, metadrive_seed: int):
        result = self._env.reset(seed=metadrive_seed)
        if not (isinstance(result, tuple) and len(result) == 2):
            raise RuntimeError("Expected MetaDrive reset() to return (obs, info).")
        return result

    def _get_vehicle(self) -> Any:
        try:
            vehicle = self._env.agent  # not the deprecated `.vehicle`
        except Exception as exc:
            raise RuntimeError(
                "MetaDrive ego vehicle (`env.agent`) is not available; was reset() called?"
            ) from exc
        if vehicle is None:
            raise RuntimeError("MetaDrive `env.agent` is None.")
        return vehicle

    def _physics_world(self) -> Any:
        """Return MetaDrive's dynamic physics world for direct lidar queries.

        ``engine.physics_world`` is a ``PhysicsWorld`` wrapper whose
        ``rayTestClosest`` lives on ``dynamic_world``.  Passing the wrapper to
        ``Lidar.perceive`` raises ``AttributeError``.  Unwrap it here so every
        consumer (observation, AEB, diagnostics) gets the object the sensor
        actually expects.
        """
        engine = getattr(self._env, "engine", None)
        world = getattr(engine, "physics_world", None)
        return getattr(world, "dynamic_world", world)

    def _apply_speed_governor(self, action: np.ndarray) -> np.ndarray:
        """Cap speed during training so the policy sees its deployment regime."""
        assert self._speed_governor_mps is not None
        governed = action.copy()
        speed = float(self._get_vehicle().speed)
        if speed > self._speed_governor_mps:
            brake = float(
                np.clip(
                    (self._speed_governor_mps - speed) / 3.0,
                    -1.0,
                    1.0,
                )
            )
            governed[1] = min(float(governed[1]), brake)
        return governed

    def _validate_action(self, action: Any) -> np.ndarray:
        try:
            arr = np.asarray(action, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Action must be numeric, got {action!r}") from exc
        if arr.shape != (2,):
            raise ValueError(
                f"Action must have shape (2,) = [steering, throttle_brake], got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Action contains NaN/inf: {arr}")
        if not self.action_space.contains(arr):
            raise ValueError(f"Action {arr.tolist()} is outside [-1, 1].")
        return arr.copy()

    def _check_action_space_once(self) -> None:
        """Cross-check our action space with MetaDrive's after the first reset."""
        if self._action_space_checked:
            return
        self._action_space_checked = True
        try:
            underlying = self._env.action_space
        except Exception:
            warnings.warn("Could not read MetaDrive action_space for cross-checking.")
            return
        if not isinstance(underlying, spaces.Box):
            warnings.warn(
                f"Unexpected MetaDrive action_space type: {type(underlying).__name__}"
            )
            return
        if underlying.shape != (2,) or not (
            np.allclose(underlying.low, -1.0) and np.allclose(underlying.high, 1.0)
        ):
            raise RuntimeError(
                f"MetaDrive action_space differs from expected Box(-1, 1, (2,)): {underlying}"
            )

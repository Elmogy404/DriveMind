"""DriveMindEnv: Gymnasium wrapper around MetaDriveEnv (RGB + 6 telemetry values).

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
import numbers
import warnings
from typing import Any, Mapping, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs.metadrive_env import MetaDriveEnv

from .observation import ObservationBuilder, image_shape_from_config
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
        "stack_size": 3,
        "norm_pixel": True,
        "sensors": {"rgb_camera": (RGBCamera, 84, 84)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "show_interface": False,
        # Reward configuration (MetaDrive 0.4.3 defaults)
        "success_reward": 10.0,
        "out_of_road_penalty": 5.0,
        "crash_vehicle_penalty": 5.0,
        "crash_object_penalty": 5.0,
        "crash_sidewalk_penalty": 0.0,
        "driving_reward": 1.0,
        "speed_reward": 0.1,
        "use_lateral_reward": False,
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


def _require_int(config: Mapping[str, Any], key: str, minimum: int) -> int:
    value = config.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or value < minimum
    ):
        raise ValueError(
            f"Config '{key}' must be an integer >= {minimum}, got {value!r}"
        )
    return int(value)


def _validate_config(config: Mapping[str, Any]) -> None:
    if not config.get("image_observation"):
        raise ValueError("DriveMindEnv requires image_observation=True.")
    if not config.get("norm_pixel"):
        raise ValueError(
            "DriveMindEnv requires norm_pixel=True (image bounds are [0, 1])."
        )
    if config.get("image_on_cuda"):
        raise ValueError("DriveMindEnv requires image_on_cuda=False (numpy images).")
    _require_int(config, "num_scenarios", 1)
    _require_int(config, "start_seed", 0)
    source = config.get("vehicle_config", {}).get("image_source")
    if source not in config.get("sensors", {}):
        raise ValueError(
            f"vehicle_config.image_source={source!r} does not match any key in 'sensors'."
        )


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
    ) -> None:
        super().__init__()
        self._env = None
        self._config = _merge_config(config)
        _validate_config(self._config)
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
            self._obs = ObservationBuilder(
                image_shape_from_config(self._config), self._dt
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
        obs = self._obs.reset(raw_obs, vehicle)
        self._check_action_space_once()

        self._scenario_index = index
        self._needs_reset = False
        info = dict(info)
        info["drivemind_scenario_index"] = index
        info["drivemind_metadrive_seed"] = metadrive_seed
        return obs, info

    def step(self, action):
        if self._env is None:
            raise RuntimeError("Environment is closed.")
        if self._needs_reset:
            raise RuntimeError(
                "Call reset() before step() (first step, or after terminated/truncated)."
            )

        act = self._validate_action(action)
        result = self._env.step(act)
        if not (isinstance(result, tuple) and len(result) == 5):
            raise RuntimeError(
                "Expected MetaDrive step() to return (obs, reward, terminated, truncated, info)."
            )
        raw_obs, reward, terminated, truncated, info = result

        vehicle = self._get_vehicle()
        obs = self._obs.step(raw_obs, vehicle, commanded_action=act)

        terminated, truncated = bool(terminated), bool(truncated)
        if terminated or truncated:
            self._needs_reset = True
        return obs, float(reward), terminated, truncated, dict(info)

    def close(self) -> None:
        env, self._env = self._env, None
        if env is not None:
            env.close()

    # ------------------------------------------------------------------ internals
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

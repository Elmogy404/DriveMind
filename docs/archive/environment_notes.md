[Back to README](../../README.md) · [Documentation index](../README.md)

# DriveMind — Simulation & Environment (archived notes)

> **Archived historical design notes.** The current observation contract is
> documented in the [README](../../README.md) and
> [`docs/ppo_v5_pure_rl.md`](../ppo_v5_pure_rl.md), with the reference
> observations in `environments/observation.py`, `environments/rl_observation.py`,
> and `environments/expert_observation.py`.

> **Current contract notice.** The binding interface is
> [`environment_api_contract.md`](environment_api_contract.md) (also archived). The default v1 observation is a **uint8**
> image in `[0, 255]` plus six telemetry values (speed, steering, yaw rate,
> next route checkpoint x/y, acceleration). The opt-in v2 observation adds a
> `(3, 3)` local waypoint key and uses four telemetry values. Sections below
> that still describe float32 `[0, 1]` pixels or previous-action telemetry are
> historical design notes.

Reference for `environments/`. Facts below are tagged where it matters:

- **[source]** verified by reading the MetaDrive 0.4.3 source (tag `MetaDrive-0.4.3`).
- **[tested]** covered by a test that was actually run (see section K).
- **[open]** not verified; must be filled in or checked before sign-off.

---

## A. Overview

`DriveMindEnv` is a single-agent Gymnasium environment that wraps MetaDrive's `MetaDriveEnv`. It turns MetaDrive's raw output into a small, stable contract for the CNN/RL members:

- observation = `{"image": RGB frame stack, "telemetry": 6 vehicle values}`;
- continuous action = `[steering, throttle_brake]` in `[-1, 1]`;
- standard Gymnasium 1.x API (`reset` -> `(obs, info)`, `step` -> `(obs, reward, terminated, truncated, info)`).

**Why a wrapper.** MetaDrive's own observation includes a 19-value state vector with privileged road/navigation information. The research question (generalization to unseen scenarios) requires the policy to see only the camera plus selected vehicle telemetry, so the wrapper drops that vector, builds the telemetry itself, validates every observation, validates the configuration, and makes scenario selection explicit and reproducible.

**Supported version.** MetaDrive **0.4.3** only (Gymnasium 1.4.0, Python 3.10). The wrapper relies on a few MetaDrive internals (section L).

**Relation to the other components.** The environment returns NumPy arrays only. Image pre-processing for the network, the CNN, telemetry fusion and the RL algorithms live outside this package (see [`environment_api_contract.md`](environment_api_contract.md)).

## B. Installation and Setup

Verified development environment (from the project record):

| Item | Value |
|---|---|
| OS | Ubuntu 26.04 under WSL |
| Python | 3.10.22 |
| MetaDrive | 0.4.3 |
| Gymnasium | 1.4.0 |
| GPU | NVIDIA RTX 3050 Laptop (not required by the environment: `image_on_cuda` must be `False`) |

Required packages used by this package: `metadrive` (0.4.3), `gymnasium`, `numpy`. Tests additionally use `pytest`. **[open]** The exact NumPy/pytest versions and the exact command used to install MetaDrive 0.4.3 are not recorded in this document; copy them from the project's requirements file or `pip freeze` so teammates can reproduce the setup.

```bash
source <path-to-your-venv>/bin/activate     # your project's virtual environment
cd <path-to>/DriveMind                      # run everything from the repository root
python -c "from environments import DriveMindEnv; print(DriveMindEnv)"
```

Import:

```python
from environments import DriveMindEnv                      # the public class
from environments.telemetry import TELEMETRY_FEATURE_NAMES  # feature names, in order
```

Only one MetaDrive instance can exist per process. Create/close environments sequentially, or use one process per environment (e.g. `SubprocVecEnv`).

### Graphics acceleration (WSL)

MetaDrive renders RGB observations headlessly through Panda3D/OpenGL. On WSL,
Mesa otherwise defaults to the `llvmpipe` software renderer, which dominated
training time in the original benchmark (~9 PPO FPS). Importing
`environments.metadrive_env` now configures rendering before Panda3D opens a
context:

- If WSL's `/dev/dxg` device exists and `GALLIUM_DRIVER` is not already set,
  select Mesa's hardware `d3d12` driver.
- If `nvidia-smi` is available and no adapter was chosen, prefer the NVIDIA
  adapter instead of a hybrid laptop's integrated GPU.
- Disable MetaDrive's hard-coded 8x MSAA (`multisamples 0`). At 84x84 this
  adds cost without useful information for the policy.

On the reference WSL machine, a 3-environment PPO smoke test improved from
about 9 FPS with software rendering to about 61 FPS with D3D12 + MSAA disabled.

Explicit settings always win:

| Variable | Default | Effect |
|---|---|---|
| `GALLIUM_DRIVER` | auto (`d3d12` on WSL) | Select the Mesa driver; set `llvmpipe` to force software rendering. |
| `MESA_D3D12_DEFAULT_ADAPTER_NAME` | auto (`NVIDIA` if detected) | Choose a D3D12 adapter by name substring. |
| `DRIVEMIND_D3D12_ADAPTER` | unset | Adapter override used only when the standard Mesa variable is unset. |
| `DRIVEMIND_WSL_GPU` | enabled | Set to `0`/`false`/`off` to skip automatic WSL D3D12 selection. |
| `DRIVEMIND_MSAA` | `0` | MSAA sample count; set `8` to restore MetaDrive's original setting. |

Keep `TrainingConfig.map_region_size` at `1024` when using three workers on a
6–8 GB WSL instance. The benchmark was observed to run out of memory with
three 2048-sized maps; `tests/benchmark_env.py` therefore defaults to 1024.

## C. Architecture

```text
MetaDrive (MetaDriveEnv)
    |  raw obs {"image", "state"}   (the 19-value "state" is never read)
    v
RGB Camera  (sensor "rgb_camera", RGBCamera 84x84, 3-frame stack)
    v
Observation Builder  (environments/observation.py)
    +---- RGB Image  -> validated, copied
    +---- Telemetry Extractor (environments/telemetry.py)  <- ego vehicle (env.agent)
              |
              v
       DriveMind Observation {"image", "telemetry"}
              |
              v
          RL Agent  (outside this package)
```

| File | Responsibility |
|---|---|
| `environments/metadrive_env.py` | `DriveMindEnv`: config merge + validation, MetaDrive lifecycle, scenario selection/seed mapping, action validation, Gymnasium API. |
| `environments/graphics.py` | WSL D3D12 driver selection and Panda3D MSAA override, applied before the first render context. |
| `environments/observation.py` | `ObservationBuilder`, `build_observation_space`, `image_shape_from_config`: extracts and validates the image, combines it with telemetry, checks `observation_space.contains`. |
| `environments/telemetry.py` | `TelemetryExtractor`, `dt_from_config`, `TELEMETRY_FEATURE_NAMES`: the 6 telemetry values and the decision timestep. |
| `environments/discrete_action_wrapper.py` | `DiscreteActionWrapper` (9 discrete actions). **[open] — see section F.** |
| `environments/__init__.py` | Exports `DriveMindEnv`. |

## D. Observation Specification

```python
obs = {"image": np.ndarray, "telemetry": np.ndarray}   # exactly these two keys
```

| Key | Shape | dtype | Range | Layout |
|---|---|---|---|---|
| `image` | `(84, 84, 3, 3)` | `float32` | `[0, 1]` | `(height, width, channels, stack_size)` |
| `telemetry` | `(6,)` | `float32` | see below | feature order below |

- Shape is `(height, width, 3, stack_size)` where height/width come from the camera config and `stack_size` from the config (defaults 84, 84, 3). Sensor entries are `(RGBCamera, width, height)`.
- **Frame stack [source]:** MetaDrive keeps the stack on the **last axis**; the **newest frame is index `-1`**, older frames shift toward index `0`. The buffer is cleared to zeros on reset, so older slots hold zeros until enough frames have been produced.
- Channels are RGB, normalized to `[0, 1]` (`norm_pixel=True`).
- The image is **not** transposed or converted to a PyTorch layout. The CNN integration layer is responsible for that.
- The observation is a copy; mutating it does not affect MetaDrive's internal buffer.

Telemetry (fixed order; `TELEMETRY_FEATURE_NAMES`):

| Index | Name | Source | Unit | Bounds in `observation_space` |
|---|---|---|---|---|
| 0 | `speed_mps` | `vehicle.speed` | m/s | unbounded |
| 1 | `steering` | `vehicle.steering` | normalized | `[-1, 1]` |
| 2 | `yaw_rate_radps` | wrapped heading delta / dt | rad/s | unbounded |
| 3 | `prev_steering_action` | latest applied `action[0]` | normalized | `[-1, 1]` |
| 4 | `prev_throttle_brake_action` | latest applied `action[1]` | normalized | `[-1, 1]` |
| 5 | `acceleration_mps2` | speed delta / dt | m/s² | unbounded |

Nothing is clipped or normalized. A value outside its bounds raises `ObservationError` instead of being repaired.

Excluded on purpose (never in the observation): lane position, distance to road borders, heading difference relative to the lane, navigation geometry/checkpoints, future route information.

```python
from environments import DriveMindEnv
from environments.telemetry import TELEMETRY_FEATURE_NAMES

env = DriveMindEnv()
try:
    obs, info = env.reset(seed=123)
    image = obs["image"]            # (84, 84, 3, 3) float32 in [0, 1]
    newest_frame = image[..., -1]   # (84, 84, 3)
    telemetry = obs["telemetry"]    # (6,) float32
    speed = telemetry[TELEMETRY_FEATURE_NAMES.index("speed_mps")]
finally:
    env.close()
```

## E. Telemetry Calculation

`dt = physics_world_step_size * decision_repeat` (MetaDrive defaults 0.02 and 5, so 0.1 s). It is computed once by `dt_from_config()` from the active MetaDrive config (falling back to the merged DriveMind config, then to the defaults) and used for both acceleration and yaw rate. It is not hard-coded. It must be finite and positive (otherwise `TelemetryError`). Read it with `env.dt`.

- **Speed:** `vehicle.speed` (m/s; not `speed_km_h`).
- **Steering:** `vehicle.steering` (normalized).
- **Yaw rate:** `delta = (heading - prev_heading + pi) % (2*pi) - pi`, then `delta / dt`, using `vehicle.heading_theta` (radians, wrapped to `[-pi, pi]`). The modulo wrapping makes a crossing of ±π produce a small rate instead of a ~2π spike.
- **Previous actions:** read from `vehicle.current_action`. **[source]** in MetaDrive 0.4.3 this is the last action appended in `before_step` (after MetaDrive's action preprocessing), initialized to `(0, 0)` and re-initialized on reset. After a `step`, it is therefore the action that produced the current state. If it is missing or malformed, the wrapper falls back to the (validated) action passed to `step`. These are commanded actions, not measured actuator states.
- **Acceleration:** `(speed - prev_speed) / dt`, from speed magnitude only.

**Reset.** At each reset the extractor stores the current speed and heading as "previous" and returns yaw rate = 0, acceleration = 0, previous actions = 0. Without this, the first step of an episode would difference against the last state of the previous episode and produce an artificial spike. The first telemetry vector therefore has `[2] == [3] == [4] == [5] == 0`.

Invalid measurements (NaN/inf, missing attribute) raise `TelemetryError` (a `ValueError`).

## F. Action Specification

Continuous (the underlying environment):

```python
spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)   # [steering, throttle_brake]
```

| Index | Meaning | Range |
|---|---|---|
| 0 | steering (negative/positive = the two steering directions in MetaDrive's convention) | `[-1, 1]` |
| 1 | throttle/brake (positive = throttle, negative = brake) | `[-1, 1]` |

`step()` rejects actions that are not shape `(2,)`, not finite, or outside `[-1, 1]` (`ValueError`); it does not clip. Standard SB3 continuous algorithms clip to the Box before calling `step`.

```python
action = np.array([0.0, 0.3], dtype=np.float32)     # straight, gentle throttle
action = np.array([-0.5, 0.0], dtype=np.float32)    # steer, no throttle
```

At construction the wrapper checks that MetaDrive's own `action_space` is `Box(-1, 1, (2,))` after the first successful reset.

### DiscreteActionWrapper — **NOT YET DOCUMENTED [open]**

`environments/discrete_action_wrapper.py` was not available to the author of this document, so the following are intentionally left unfilled rather than guessed:

- constructor signature;
- the exact mapping of the 9 discrete actions (0–8) to `[steering, throttle_brake]`;
- the resulting `action_space` / observation pass-through behavior.

Member 1 must paste the mapping table here (see `environment_api_contract.md`, Interface 3).

## G. Environment API

```python
env = DriveMindEnv(config=None, scenario_index=None)
obs, info = env.reset(seed=123, options={"scenario_index": 0})
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

**Constructor.**
- `config`: optional mapping of MetaDrive/DriveMind overrides, merged recursively over the defaults (section J). Validated before MetaDrive is created; invalid values raise `ValueError` naming the key.
- `scenario_index`: optional fixed scenario index (`0 <= k < num_scenarios`); used by every reset unless overridden by `reset(options=...)`.

**`reset(seed=None, options=None)` -> `(obs, info)`**
- `seed`: Gymnasium RNG seed. Seeds only the wrapper's own RNG (`env.np_random`). It is **never** sent to MetaDrive, so any integer is valid.
- `options`: only `{"scenario_index": k}` is supported; unknown keys raise `ValueError`.
- `info`: MetaDrive's info dict plus `drivemind_scenario_index` and `drivemind_metadrive_seed`.

**`step(action)` -> `(obs, reward, terminated, truncated, info)`**
- `reward` is MetaDrive's reward as a Python `float`; `terminated`/`truncated` are Python `bool`s kept separate; `info` is a copy of MetaDrive's info dict.

**`close()`** is idempotent. After closing, `reset`/`step` raise `RuntimeError`.

**Other public members:** `env.dt` (decision interval, s), `env.config` (copy of the merged config), `env.current_scenario_index`, `env.action_space`, `env.observation_space`.

**Scenarios and seeds.**
- *Scenario index* = position in `[0, num_scenarios)`.
- *MetaDrive seed* = `start_seed + scenario_index`. **[source]** MetaDrive's `reset(seed)` takes an absolute scenario seed and asserts `start_index <= seed < start_index + num_scenarios` (with `start_index = start_seed`). With the defaults (`start_seed=4`, `num_scenarios=1`) the only valid MetaDrive seed is 4.
- *Random selection*: when no index is given, the wrapper draws one from its own RNG (`self.np_random.integers(0, num_scenarios)`).
- *Reproducibility*: calling `reset(seed=s)` first makes the sequence of scenario indices reproducible. Reproducibility of the content of a scenario (traffic, frames) beyond the scenario seed relies on MetaDrive and is **[open]** (check with the determinism test).

**After an episode ends.** When `terminated` or `truncated` is `True`, the next `step()` raises `RuntimeError` until `reset()` is called. This prevents stepping a finished MetaDrive episode and corrupting telemetry state.

## H. Reward Configuration

Configured values (defaults in `_default_metadrive_config()`):

| Key | Value | Used as |
|---|---|---|
| `success_reward` | 10.0 | reward on reaching the destination |
| `out_of_road_penalty` | 5.0 | reward = −5.0 when out of road |
| `crash_vehicle_penalty` | 5.0 | reward = −5.0 on vehicle collision |
| `crash_object_penalty` | 5.0 | reward = −5.0 on object collision |
| `crash_sidewalk_penalty` | 0.0 | reward = −0.0 on sidewalk collision (see note) |
| `driving_reward` | 1.0 | coefficient on forward progress along the lane |
| `speed_reward` | 0.1 | coefficient on speed / max speed |
| `use_lateral_reward` | False | if True, scales the driving term by lane-centering |

**Actual behavior [source].** Each step MetaDrive computes
`step_reward = driving_reward * (progress along lane) * lateral_factor + speed_reward * (speed_km_h / max_speed_km_h)` (with a sign factor for negative roads; `lateral_factor = 1` unless `use_lateral_reward`). The value is returned in `info["step_reward"]`. The returned reward is then **replaced** by the first matching case, in this priority order:

1. destination reached → `+success_reward`
2. out of road → `−out_of_road_penalty`
3. vehicle collision → `−crash_vehicle_penalty`
4. object collision → `−crash_object_penalty`
5. sidewalk collision → `−crash_sidewalk_penalty`

So on a terminal step the returned reward is the terminal value, not `step_reward`.

**Note on sidewalk collisions.** With `on_continuous_line_done=True` (our default), MetaDrive's out-of-road test already includes `crash_sidewalk`, so a sidewalk collision is scored by case 2 (`out_of_road_penalty`) and `crash_sidewalk_penalty` is effectively never reached. Behavior unchanged; documented so the value is not misread.

The reward function is MetaDrive's; DriveMind does not modify it.

## I. Termination and Truncation

**Terminated** (`terminated=True`) when any of these hold **[source]**:

| Event | Condition | `info` flag |
|---|---|---|
| Destination reached | always | `arrive_dest` |
| Off-road | `out_of_road_done=True` (default) | `out_of_road` |
| Vehicle collision | `crash_vehicle_done=True` (default) | `crash_vehicle` |
| Object collision | `crash_object_done=True` (default) | `crash_object` |
| Human collision | `crash_human_done=True` (default) | `crash_human` |
| Building collision | **always** (no config switch) | `crash_building` |

What counts as "out of road" depends on config: not on the lane; plus (default `on_continuous_line_done=True`, `out_of_route_done=False`) touching yellow/white continuous lines or a sidewalk; plus broken lines only if `on_broken_line_done=True`; `out_of_route_done=True` uses route departure instead of the continuous-line rule.

**Truncated** (`truncated=True`) when the horizon is reached: `info["max_step"]` is set when the episode length reaches `horizon` (default **1000** steps). With `truncate_as_terminate=False` (default) this is reported as `truncated=True, terminated=False`. If `truncate_as_terminate=True`, MetaDrive also reports `terminated=True` at the horizon. `terminated` and `truncated` are never merged by DriveMind.

`horizon=None` (no limit) is accepted by MetaDrive but rejected by DriveMind validation.

Other flags in `info`: `crash` (aggregate of all crash types), `crash_sidewalk`, `route_completion`, `env_seed`, `step_reward`, `cost`, `episode_reward`, `episode_length`.

## J. Configuration Reference

Defaults come from `_default_metadrive_config()`. Overrides are merged **recursively** into a fresh copy: nested dicts merge key by key (e.g. overriding `sensors={"rgb_camera": (RGBCamera, 64, 48)}` keeps the other defaults and replaces only that entry), other values replace the default. The caller's dict and the defaults are never mutated. Validation never casts values.

**Fixed DriveMind invariants** (violations raise `ValueError`): `image_observation=True` (the policy needs images; MetaDrive also drops camera sensors otherwise), `norm_pixel=True` (images are float32 in [0, 1]), `image_on_cuda=False` (NumPy images), `use_render=False` and `show_interface=False` (headless training).

| Key | Default | Type | Constraint | Description |
|---|---|---|---|---|
| `use_render` | `False` | bool | must be `False` | No window. |
| `image_observation` | `True` | bool | must be `True` | Image observation mode. |
| `image_on_cuda` | `False` | bool | must be `False` | Keep images in RAM as NumPy. |
| `norm_pixel` | `True` | bool | must be `True` | Pixel values in [0, 1]. |
| `show_interface` | `False` | bool | must be `False` | No on-screen interface. |
| `num_scenarios` | `1` | int | `>= 1` | Number of scenarios. |
| `start_seed` | `4` | int | `>= 0` | First scenario seed. |
| `traffic_density` | `0.1` | real | finite, `[0, 1]` | Fraction of spawn points used. MetaDrive enforces no range; DriveMind restricts it (negative values mis-slice, values above 1 saturate silently). |
| `stack_size` | `3` | int | `>= 1` | Frames stacked on the last axis. |
| `sensors` | `{"rgb_camera": (RGBCamera, 84, 84)}` | mapping | entry named by `image_source` must be `(RGBCamera or subclass, width, height)`, positive ints | Camera definition. 84×84 is not enforced; any positive size works. |
| `vehicle_config` | `{"image_source": "rgb_camera"}` | mapping | `image_source` must be a key of `sensors` | Camera used for the observation. |
| `success_reward` | `10.0` | real | finite, `>= 0` | See H. |
| `out_of_road_penalty` | `5.0` | real | finite, `>= 0` | See H. |
| `crash_vehicle_penalty` | `5.0` | real | finite, `>= 0` | See H. |
| `crash_object_penalty` | `5.0` | real | finite, `>= 0` | See H. |
| `crash_sidewalk_penalty` | `0.0` | real | finite, `>= 0` | See H. |
| `driving_reward` | `1.0` | real | finite (may be negative) | See H. |
| `speed_reward` | `0.1` | real | finite (may be negative) | See H. |
| `use_lateral_reward` | `False` | bool | bool | See H. |
| `horizon` | `1000` | int | `>= 1` | Max steps per episode. |
| `truncate_as_terminate` | `False` | bool | bool | See I. |
| `out_of_route_done` | `False` | bool | bool | See I. |
| `out_of_road_done` | `True` | bool | bool | See I. |
| `on_continuous_line_done` | `True` | bool | bool | See I. |
| `on_broken_line_done` | `False` | bool | bool | See I. |
| `crash_vehicle_done` | `True` | bool | bool | See I. |
| `crash_object_done` | `True` | bool | bool | See I. |
| `crash_human_done` | `True` | bool | bool | See I. |

Optional keys, validated only when you supply them:

| Key | MetaDrive default | Constraint |
|---|---|---|
| `physics_world_step_size` | `0.02` | real, finite, `> 0` |
| `decision_repeat` | `5` | int, `>= 1` |
| `is_multi_agent`, `discrete_action` | `False` | must be `False` if given (single-agent, continuous Box actions) |

Together the two timing keys must give a finite positive `dt`. All other MetaDrive keys (map, `accident_prob`, `random_traffic`, ...) are passed through **unvalidated**.

## K. Testing

Only tests that exist and have been run are listed.

1. **Configuration validation** — `python -m pytest -v tests/test_config_validation.py`
   - Developer run (before the last additions): `382 passed in 88.99s`.
   - Covers booleans (incl. DriveMind invariants), integers, numerics/rewards/traffic density, camera and `image_source`, timestep, config immutability and merge, constructor behavior with a dummy simulator, scenario-index validation, and real MetaDrive integration tests (default config, custom stack, custom resolution, custom rewards/horizon).
   - Five tests for the action-space cross-check (`TestActionSpaceCrossCheck`) were added afterwards. They passed in the author's sandbox together with all other non-integration tests (`383 passed, 4 skipped`; skipped = the 4 MetaDrive integration tests, because MetaDrive/panda3d is not installable there). **[open]** Re-run the full file on the real environment and update this line.
2. **Runtime smoke test** (developer's script) — verified: initialization and reset, image shape `(84, 84, 3, 3)`, telemetry shape `(6,)`, data types, observation-space validation, 20 continuous steps, finite reward, clean close. Recorded output: reward `-5.753912415431677e-05`, all `[PASS]`. **[open]** Record the script's path/command here.

**Known warnings under WSL: [open]** — not recorded in the material available to the author; list them here as they are observed.

Before sign-off also run `python examples/environment_usage.py` on the real setup (so far it has only been run against a stand-in simulator).

## L. Known Limitations

- **Observation design.** Only RGB (3 frames) + 6 telemetry values; no route/lane information, so the task is partially observable by design. Acceleration and yaw rate are finite differences over one decision step (0.1 s) and can be noisy.
- **MetaDrive version dependency.** Written and checked against 0.4.3. Internals relied on: `env.agent`, `vehicle.speed / steering / heading_theta / current_action`, `env.config`, `env.action_space`, `reset(seed=)` meaning an absolute scenario seed in `[start_seed, start_seed + num_scenarios)`, and the `info` keys listed in I.
- **Single agent only.** One ego vehicle; `is_multi_agent=True` is rejected. One MetaDrive instance per process.
- **Headless only.** `use_render` and `show_interface` must be `False`.
- **Finite episodes only.** `horizon` must be an integer `>= 1`.
- **Reproducibility.** Scenario order is reproducible from the Gymnasium seed. Exact reproducibility of frames/traffic for a given scenario seed and action sequence was not verified by the author **[open]**.
- **Integration still required elsewhere.** The image has 4 dimensions, so the CNN/RL code must supply its own feature extractor and handle the frame-stack axis (e.g. Stable-Baselines3's default image extractor expects 3-D images; per its documentation a 4-D `Box` would be flattened rather than passed through a CNN — not tested here). Conversion to PyTorch layout is the CNN member's job. Discrete control needs `DiscreteActionWrapper`, whose mapping is not yet documented here.

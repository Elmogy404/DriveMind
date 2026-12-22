[Back to README](../../README.md) · [Documentation index](../README.md)

# DriveMind — Environment API Contract (archived)

> **Archived historical design notes.** This contract predates the v3/v4/v5
> observation extensions and contains unfilled placeholders. Current contracts
> live in the [README](../../README.md), [`ppo_v5_pure_rl.md`](../ppo_v5_pure_rl.md),
> and the `environments/` source.

Binding interface between Member 1 (environment) and the CNN, RL, discrete-RL and evaluation members. Details and background: [`environment_notes.md`](environment_notes.md). If this contract and the code ever disagree, treat it as a bug and tell Member 1.

Common rules:

- Import with `from environments import DriveMindEnv`.
- Everything the environment returns is a **NumPy array / Python scalar**. No PyTorch tensors.
- The default observation is the legacy **v1** contract. The navigation-aware
  **v2** contract is opt-in (`navigation_observation=True`, or
  `TrainingConfig.observation_version="v2"`). Do not change, reorder, add or
  drop observation keys or telemetry entries on the consumer side.
- Call `reset()` before the first `step()` and again after every `terminated or truncated`.
- One MetaDrive instance per process.

---

## Interface 1 — CNN member

**You receive**

```python
image = obs["image"]
```

| Property | Value |
|---|---|
| type | `np.ndarray` |
| shape | `(84, 84, 3, 3)` = `(height, width, channels, stack_size)` |
| dtype | `uint8` |
| range | `[0, 255]` (raw pixels; the PPO feature extractor divides by 255) |
| frame stack | last axis; **newest frame = index `-1`**; after a reset the older slots are zeros until filled |

**You must**

- Handle the frame-stack axis yourself (e.g. `image[..., -1]` for one frame, or fold the stack into channels).
- Convert to your tensor layout yourself. Example for "stack folded into channels, channels-first":

```python
import numpy as np
x = obs["image"]                                  # (H, W, C, S)
x = np.transpose(x, (2, 3, 0, 1))                 # (C, S, H, W)
x = x.reshape(-1, x.shape[2], x.shape[3])         # (C*S, H, W) = (9, 84, 84)
# then torch.from_numpy(x) in your own code
```

- Read the shape from `env.observation_space["image"].shape` instead of hard-coding it where possible (height/width/stack are configurable; the defaults above are what is delivered).

**You must not** assume a different layout, expect tensors, or rely on privileged road/lane/route information (none is provided by design).

> Stable-Baselines3 note (from its documentation, **not tested here**): its default image CNN expects 3-D image spaces. A 4-D `image` space will not use it, so a custom features extractor is required.

## Interface 2 — RL member (continuous control)

**Observation v1 (default, backward compatible)** (exactly these keys):

```python
obs = {
    "image":     np.ndarray,   # (84, 84, 3, 3) uint8 in [0, 255]
    "telemetry": np.ndarray,   # (6,) float32
}
```

Telemetry order (fixed; names in `environments.telemetry.TELEMETRY_FEATURE_NAMES`):

| Index | Name | Unit |
|---|---|---|
| 0 | `speed_mps` | m/s |
| 1 | `steering` | normalized, [-1, 1] |
| 2 | `yaw_rate_radps` | rad/s |
| 3 | `nav_checkpoint_x` | next route checkpoint, forward, scaled/clipped by 50 m |
| 4 | `nav_checkpoint_y` | next route checkpoint, lateral, scaled/clipped by 50 m |
| 5 | `acceleration_mps2` | m/s² |

Positive lateral values are left, negative values are right, matching
MetaDrive's local-coordinate convention.

**Observation v2 (opt-in navigation contract)**:

Enable it with `DriveMindEnv(..., navigation_observation=True)` or
`TrainingConfig(observation_version="v2")`. It adds a dedicated navigation key:

```python
obs = {
    "image":      np.ndarray,  # (84, 84, 3, 3) uint8 in [0, 255]
    "telemetry":  np.ndarray,  # (4,) float32
    "navigation": np.ndarray,  # (3, 3) float32
}
```

Telemetry v2 order (`TELEMETRY_FEATURE_NAMES_NO_NAV`):

| Index | Name | Unit |
|---|---|---|
| 0 | `speed_mps` | m/s |
| 1 | `steering` | normalized, [-1, 1] |
| 2 | `yaw_rate_radps` | rad/s |
| 3 | `acceleration_mps2` | m/s² |

Navigation rows are the next three **route** lane endpoints in the ego frame:

| Column | Name | Range |
|---|---|---|
| 0 | forward offset / `waypoint_scale_m` (default 100 m) | [-1, 1] |
| 1 | lateral offset / `waypoint_scale_m` | [-1, 1] |
| 2 | valid mask | 0 or 1 |

Missing/short-route waypoints are all-zero with `valid=0`. Use the
`DriveMindNavigationFeatureExtractor` for v2; the v1 extractor accepts only the
v1 contract.

Telemetry and navigation values are **not normalized** by the environment. Any
normalization belongs to your encoder and must not change the environment.

**Action** you send to `env.step(action)`:

```python
action = np.array([steering, throttle_brake], dtype=np.float32)   # shape (2,), each in [-1, 1]
```

Space: `Box(-1.0, 1.0, (2,), float32)`. The environment raises `ValueError` for wrong shape, NaN/inf or out-of-range values; it does not clip, so clip in your policy/algorithm output.

**Return values**

```python
obs, reward, terminated, truncated, info = env.step(action)
```

`reward` is a Python `float`. With `reward_version="legacy"` (default) it is
MetaDrive's reward plus the original DriveMind shaping. With
`reward_version="v2"` it is the component-based route-aware reward; its signed
components are exposed in `info` as `reward_progress`, `reward_time`,
`reward_lane`, `reward_low_speed`, `reward_overspeed`, `reward_smoothness`,
`reward_terminal`, and `reward_total`. `terminated` and `truncated` are separate
Python `bool`s: bootstrap the value on `truncated` (time limit) but not on
`terminated`. The RL implementation must preserve the observation contract (no
extra keys, no reordering).

Reward-v2 defaults (`environments.reward.RewardV2Config`): target 35 km/h,
minimum 15 km/h, safe maximum 50 km/h, progress weight 0.5, time cost 0.02,
lane cost 0.05, low-speed cost 0.05, overspeed cost 0.2, steering-smoothness
cost 0.05, success +100, out-of-road -20, vehicle/object crash -30, sidewalk
crash -10. V2 deliberately does **not** add MetaDrive's raw dense reward.

## Interface 3 — Discrete RL member (DQN)

Use `DiscreteActionWrapper` (`environments/discrete_action_wrapper.py`) around `DriveMindEnv`; do not map integers to actions yourself.

**Mapping of integers 0–8 to `[steering, throttle_brake]`: NOT YET FILLED IN.**
The wrapper source was not available when this contract was written. Member 1 must paste the table below from the code (do not guess):

| Action id | steering | throttle_brake |
|---|---|---|
| 0 | _fill from code_ | _fill from code_ |
| 1 | _fill from code_ | _fill from code_ |
| 2 | _fill from code_ | _fill from code_ |
| 3 | _fill from code_ | _fill from code_ |
| 4 | _fill from code_ | _fill from code_ |
| 5 | _fill from code_ | _fill from code_ |
| 6 | _fill from code_ | _fill from code_ |
| 7 | _fill from code_ | _fill from code_ |
| 8 | _fill from code_ | _fill from code_ |

The observation is the same dictionary as in Interface 2. Whatever the table says, every continuous value sent to the underlying environment must lie in `[-1, 1]` in the order `[steering, throttle_brake]`.

## Interface 4 — Evaluation

Compute metrics from **actual episode outcomes in `info`**, not from the reward alone (rewards depend on configurable coefficients and can be negative or small for many reasons).

Flags in the step `info` (MetaDrive 0.4.3, verified in its source): `arrive_dest`, `out_of_road`, `crash`, `crash_vehicle`, `crash_object`, `crash_building`, `crash_human`, `crash_sidewalk`, `max_step`, `route_completion`, `env_seed`, `episode_reward`, `episode_length`. DriveMind adds `drivemind_scenario_index` and `drivemind_metadrive_seed` to the **reset** info only.

| Metric | Record per episode | How to compute |
|---|---|---|
| Success rate | `arrive_dest` | fraction of episodes where the flag is True on the final step |
| Collision rate | `crash` (and the per-type flags) | fraction of episodes where `crash` was True at any step (episodes may continue after a non-terminating collision type if you disabled its `*_done` switch) |
| Off-road rate | `out_of_road` | fraction of episodes where it was True at any step. With default config this also covers continuous-line and sidewalk contact |
| Average reward | sum of the returned `reward` | mean over episodes (also store `info["episode_reward"]` as a cross-check) |
| Episode length | step count (`info["episode_length"]`) | mean/median; note whether the episode ended by `terminated`, `truncated` (`max_step`) or your own step cap |
| Training time | wall-clock | measure in the training code (not provided by the environment) |
| Inference time | wall-clock per `policy(obs)` call | measure in the evaluation code; exclude `env.step` time and report both if useful |
| Generalization | all of the above on unseen scenarios | see below |

Also store per episode: `drivemind_scenario_index` / `env_seed`, `terminated`, `truncated`, `route_completion` (final), seed of the run and the config used (`env.config`).

**Generalization protocol.** Scenarios are PG maps identified by seed. Use **disjoint seed ranges** for training and evaluation, e.g. train with `start_seed=A, num_scenarios=N` and evaluate with a different `start_seed=B` such that the ranges `[A, A+N)` and `[B, B+M)` do not overlap. Create the evaluation environment in a separate process, or after closing the training environment (one MetaDrive instance per process). Evaluate with a fixed list of scenario indices (`reset(options={"scenario_index": k})`) so results are comparable across algorithms.

**Handling episode ends.** Read the flags from the `info` of the last step of the episode (and keep running `any(...)` for flags such as `crash`/`out_of_road` if episodes can continue past them). Always check `terminated` and `truncated` separately; a horizon end (`truncated=True`) is not a failure by itself.

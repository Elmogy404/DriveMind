# Observation v6: VAE + route-aware navigation planner

[Back to README](../README.md) · [Documentation index](README.md)

Observation v6 extends the v5 pure-RL observation without changing the
v5 contract, the action space, the PPO algorithm, or the reward design.

## Architectural decisions

1. **New observation version instead of mutating v5.**
   Existing v5 checkpoints, `VecNormalize` statistics, and evaluation reports
   expect exactly five keys (`image`, `telemetry`, `waypoints`, `gps_imu`,
   `traffic_light`).  v6 keeps those keys and shapes unchanged and adds a
   sixth key, `navigation_planner`.  The action space remains
   `Box(-1, 1, (2,), float32)`.

2. **Reuse the existing VAE.**
   `vision/vae.py`, `scripts/train_camera_vae.py`, and
   `DriveMindCameraVAEFeatureExtractor` already implement the convolutional
   VAE for 84×84×3 camera frames.  v6 uses the same frozen VAE checkpoint and
   deterministic latent encoding (`mu`); no second VAE architecture is
   introduced.  The feature extractor accepts an optional `planner_dim`
   argument so v5 (`planner_dim=0`) remains byte-for-byte compatible in
   behavior.

3. **Reuse the v5 selected-route sampler.**
   `sample_route_geometry()` in `environments/rl_observation.py` is shared by
   the v5 15-waypoint extractor and the new planner extractor.  Both therefore
   observe the same selected route from MetaDrive's navigation module.

4. **No changes to PPO or reward design.**
   v6 only changes the observation construction, feature-extractor input
   dimension, contract validation, and normalization key list.

## Observation contract

The v6 Dict observation contains:

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `image` | `(84, 84, 3, 1)` | `uint8` | Front RGB camera frame, `[0, 255]` |
| `telemetry` | `(4,)` | `float32` | Speed, steering, yaw rate, acceleration |
| `waypoints` | `(15, 3)` | `float32` | Next 15 route waypoints at 4–60 m |
| `gps_imu` | `(10,)` | `float32` | Existing v5 GPS/IMU/dynamics vector |
| `traffic_light` | `(4,)` | `float32` | One-hot traffic light; `unknown` on procedural maps |
| `navigation_planner` | `(11,)` | `float32` | Route-aware planner features described below |

### `navigation_planner` features

All values are normalized, finite, and bounded in `[-1, 1]` (distances and
flags lie in `[0, 1]`).

| Index | Name | Definition |
|---:|---|---|
| 0 | `next_waypoint_forward` | Forward ego-frame offset to the route point 4 m ahead, divided by `waypoint_scale_m` (default 100 m) |
| 1 | `next_waypoint_lateral` | Lateral ego-frame offset to that waypoint, same scaling |
| 2 | `next_waypoint_distance` | Euclidean distance to that waypoint / `waypoint_scale_m` |
| 3 | `target_waypoint_distance` | Remaining route distance to the route destination (`(1 - route_completion) * total_length`) / `waypoint_scale_m` |
| 4 | `heading_error` | Wrapped `vehicle.heading_theta - route_heading` / π; positive means vehicle heading is left/CCW of route tangent |
| 5 | `road_curvature` | Signed local curvature in 1/m estimated from a 4 m span of the route polyline, divided by `0.2` (m⁻¹) and clipped; positive = left/CCW bend |
| 6 | `next_turn_distance` | Distance to the start of the next route heading change ≥ 25° within a 60 m horizon / 60 m; `1.0` when no turn is found |
| 7 | `next_turn_direction` | Signed heading deviation when the turn is detected / π; `0.0` when no turn |
| 8 | `next_waypoint_valid` | `1.0` when next-waypoint features are available |
| 9 | `next_turn_valid` | `1.0` when a turn was detected within the horizon |
| 10 | `route_valid` | `1.0` when route geometry (dense samples or fallback checkpoints) was available |

The target waypoint is defined as the route destination.  If the route length
or completion is unavailable, `target_waypoint_distance` remains `0.0`; the
other route features still use the sampled route geometry.

## Potential issues and limitations

- **Curvature/turn thresholds are fixed defaults** in
  `environments/navigation_planner.py` and are constructor-configurable for
  tests.  They are not exposed as `TrainingConfig` fields to avoid changing
  training configuration in this addition.
- **Next-turn detection** uses the dense 0.5 m selected-route polyline and a
  25° cumulative heading-deviation threshold.  Smooth curves can therefore be
  reported as turns if they accumulate enough heading change within the
  horizon.  This is intentional for route following, but threshold tuning may
  be needed after training.
- **Route fallback:** if the dense route cannot be reconstructed, the planner
  falls back to MetaDrive's two public checkpoints.  Curvature and next-turn
  detection are then unavailable and remain zero/invalid.
- **Traffic lights:** the v6 environment inherits the v5 traffic-light slot,
  which remains `[0, 0, 0, 1]` on current procedural maps.
- **Known pre-existing issues outside this change:** v1/v2/v3 image feature
  extractors rely on SB3 image normalization that does not trigger for 4-D
  image spaces; v5/v6 use an explicit `/255` scaling in the VAE extractor.
  v5 bundles also store the VAE path externally.  These are left unchanged to
  avoid unrelated refactoring.

## Training and evaluation

```bash
# Train v6 (same PPO setup as v5, adds navigation planner features)
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_ppo_v5.py \
  --observation-version v6 \
  --timesteps 1000000 \
  --vae checkpoints/vae_metadrive/vae.pt \
  --experiment-name ppo_v6_camera_vae_planner \
  --num-envs 3

# Evaluate a v6 checkpoint using its run_config.json snapshot
PYTHONPATH=.:metadrive .venv/bin/python -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_v6_camera_vae_planner/best/best_model.zip \
  --vecnormalize checkpoints/ppo_v6_camera_vae_planner/best/best_vecnormalize.pkl \
  --config-json checkpoints/ppo_v6_camera_vae_planner/run_config.json \
  --episodes 100 --start-seed 200000 --device cuda
```

Tests:

```bash
PYTHONPATH=.:metadrive .venv/bin/python -m pytest -q \
  tests/test_navigation_planner.py \
  tests/test_vae_planner_v6.py \
  tests/test_rl_v6_observation.py
```

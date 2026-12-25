# Observation v7: v6 + lidar and obstacle features

[Back to README](../README.md) · [Documentation index](README.md)

Observation v7 keeps the full v6 observation contract and adds two
sensor-based obstacle-awareness keys.  It targets the dominant failure mode
seen in the v6 evaluation: collisions (~59% of held-out failures) while only
camera/route observations were available to the policy.

## What is added

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `lidar` | `(60,)` | `float32` | 360° lidar hit fractions in `[0, 1]` (0 close, 1 clear), same contract as v3 |
| `obstacle_features` | `(9,)` | `float32` | Compact sector/clearance/safety features derived from the same lidar cloud |

### `obstacle_features`

| Index | Name | Meaning |
|---:|---|---|
| 0 | `front_clearance` | Minimum lidar fraction within ±30° (closest obstacle ahead) |
| 1 | `front_left_clearance` | Minimum fraction in the front-left sector (-90°..-30°) |
| 2 | `front_right_clearance` | Minimum fraction in the front-right sector (+30°..+90°) |
| 3 | `rear_clearance` | Minimum fraction outside ±90° |
| 4 | `all_clearance` | Minimum fraction across all rays |
| 5 | `front_ttc` | `clip(front_distance / max(speed, 0.1) / 5.0, 0, 1)` — higher is safer |
| 6 | `front_closing_speed` | Temporal change in front distance / `dt`, normalized by 20 m/s and clipped `[-1, 1]`; positive = closing |
| 7 | `front_nearest_bearing` | Bearing of closest front ray in `[-1, 1]`; positive = left (ego-frame convention) |
| 8 | `lidar_valid` | `1.0` if a valid lidar cloud was available, else `0.0` |

Lidar index 0 points forward and indices increase clockwise.  When the sensor
is unavailable, `lidar` is all-clear (`1.0`) and `lidar_valid=0`, keeping all
observations finite.

## Feature extractor and VAE reuse

`DriveMindCameraVAEFeatureExtractor` now supports optional `lidar_dim` and
`obstacle_dim` parameters in addition to `planner_dim`:

- v5 defaults: `planner_dim=0`, `lidar_dim=0`, `obstacle_dim=0`
- v6: `planner_dim=11`
- v7: `planner_dim=11`, `lidar_dim=60`, `obstacle_dim=9`

The existing frozen VAE is unchanged and reused for v7.  Lidar is encoded by
the existing `vision/lidar_encoder.py` MLP branch; obstacle features and the
v6 planner/telemetry features feed the state encoder.  `in_channels=3` VAE
inputs remain single-frame `(84, 84, 3, 1)`.

## Normalization

`VecNormalize` for v7 normalizes:

```text
telemetry, waypoints, gps_imu, traffic_light,
navigation_planner, obstacle_features
```

`image` and `lidar` are left unnormalized (image is uint8, lidar is already in
`[0, 1]`).

## Verification and quick evaluation finding

- New unit tests cover obstacle sector clearances, closing-speed history,
  left-positive bearing, invalid lidar fallback, v7 feature-extractor
  gradients and real-MetaDrive v7/v6 contracts.
- Before retraining, the v6 912k best checkpoint was evaluated on validation
  seeds `100000..100019` with an external speed governor (6.5 m/s) and AEB
  (8 m, 1.5 s TTC): **55% success / 86.0% route / 614 mean length** versus
  **25% success / 65.9% route** without the safety layer.  This confirms that
  speed/obstacle reaction is a major lever; v7 trains the policy to learn this
  from lidar observations rather than relying on an external layer.

## Potential issues

- Added sector clearances use fixed 30°/90° boundaries and a 5 s TTC horizon.
- Closing speed is a one-step temporal difference (`dt=0.1 s`) and can be
  noisy when lidar fractions quantize; it is clipped to `[-1, 1]`.
- Lidar observations describe geometry, not object class; lidar rays can also
  hit lane boundaries/curbs depending on MetaDrive detector masks.
- v7 uses the same baseline RewardV3 scales and PPO setup; no PPO or reward
  redesign is bundled with the observation change.

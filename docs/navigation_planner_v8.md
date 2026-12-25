# Observation v8: v7 + explicit lead-vehicle features + stability reward profile

[Back to README](../README.md) · [Documentation index](README.md)

Observation v8 keeps v7 (VAE + navigation planner + lidar + obstacle features)
and adds explicit **lead-vehicle** features so the policy can see and learn to
brake for a vehicle directly ahead rather than only raw lidar rays.

## New observation key: `lead_vehicle` (6,)

| Index | Name | Meaning |
|---:|---|---|
| 0 | `lead_exists` | 1 if a forward vehicle is detected within range |
| 1 | `lead_gap` | Forward gap in metres / 50 m (1.0 when no lead) |
| 2 | `lead_closing_speed` | Closing speed (ego approaching lead) / 20 m/s, clipped [-1, 1] |
| 3 | `lead_ttc` | Time-to-collision proxy / 5 s (1.0 when clear/no lead) |
| 4 | `lead_lateral_offset` | Lateral offset / 2 m, left-positive, clipped [-1, 1] |
| 5 | `lead_same_lane` | 1 if the lead is within ±2 m laterally |

Lead vehicles are extracted from the objects returned by the MetaDrive lidar
sensor (`Lidar.perceive` -> `detected_objects`) and ego-frame relative
positions/velocities, not from privileged simulator state.

## New reward/stability profile (v8 training script only)

Defaults for existing obs versions are unchanged; `scripts/train_ppo_v5.py`
applies this profile when `--observation-version v8`:

- target speed **20 km/h**, min **15 km/h**, max **25 km/h**
- overspeed penalty **0.75**
- steering smoothness penalty **0.10**, deadband **0.03**
- yaw-rate penalty **0.05** (max 1 rad/s normalized)
- lead-following penalty **0.35** with 2.0 s safe headway and 4 m min gap,
  using a 1 s closing-speed projection
- baseline terminal penalties remain success 100, out-of-road 20, vehicle/object
  crash 30, sidewalk crash 10

The goal is to reduce the high-speed/oscillatory behavior and the observed
59% collision failure mode in v6.

## Wiring

`RLV8Env` extends `RLV7Env`; `VecNormalize` keys for v8 are:

```text
telemetry, waypoints, gps_imu, traffic_light,
navigation_planner, obstacle_features, lead_vehicle
```

`image` and `lidar` remain unnormalized. The existing frozen VAE is reused;
the feature extractor accepts optional `lead_dim=6` in addition to
`planner_dim`, `lidar_dim`, and `obstacle_dim`.

## Verification results

- **Validation (20 episodes, seeds `100000..100019`):** best checkpoint at
  304,128 steps — **60.0% success, 86.1% route, 532.1 mean length, +145.21
  reward, 6.28 m/s mean speed**; 12 success / 6 collision / 2 out-of-road.
- **Held-out test (100 episodes, seeds `200000..200099`):** **55.0% success,
  83.1% route, 513.4 mean length, +131.07 reward, 6.30 m/s mean speed**;
  55 success / 37 collision / 8 out-of-road.
- Training was stopped at ~645k after a 608,256 validation regression
  (25% success / 63.9% route); the 304,128 best checkpoint is preserved.
- Full test coverage: 514 tests passing (including v8 contracts, lead
  features, stability/lead reward terms, and wiring).

## Limitations

- Lead detection is geometric (nearest forward object within 50 m and ±8 m
  lateral, preferring ±2 m in-lane candidates); lidar detection boundaries
  and occlusion can hide vehicles.
- TTC uses longitudinal closing speed only and a 5 s cap; lateral collision
  risk is represented separately by lidar sectors and the existing waypoint
  planner.
- v8 is a fresh observation contract (new key); v7 checkpoints are not
  directly loadable into v8.
- Steering/tire oscillation is reduced but still visible; next fixes include
  steering rate limiting/low-pass filtering, quadratic smoothness terms, and
  short temporal history.
- Remaining held-out failures are dominated by collisions (37%); the
  pure-RL result is still below the 85% target and is separate from the
  privileged v4 student.

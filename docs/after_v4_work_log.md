# DriveMind work after v4 (v5 → v8)

This document summarizes the architecture changes, experiments, fixes, and
findings after the privileged v4 lidar/state student.  It is a working log of
the pure-RL camera + sensor campaign and the lead-vehicle/stability work done
on 24–26 December 2026.

> **Git status:** none of these changes are committed yet.  The working tree
> contains modified tracked files and new untracked modules/docs/tests; some
> tracked files also had pre-existing uncommitted changes before this work
> (notably `environments/reward_v3.py`, `scripts/train_ppo_v5.py`,
> `tests/test_reward_v3.py`, `training/config.py`, `training/train.py`).

---

## 1. Baseline: what v4 and v5 already were

- **v4:** privileged 275-d MetaDrive `LidarStateObservation` student trained
  with BC + DAgger + PPO fine-tuning.  No camera.  Best validation 25% was
  not v4: v4 reached 86% validation / 87% combined held-out governed test and
  90% raw on Test B; it is a separate privileged track.
- **v5:** pre-existing pure-RL front-camera + VAE + 15-waypoint + GPS/IMU +
  traffic-light observation contract:
  - `image` `(84,84,3,1)` uint8
  - `telemetry` `(4,)`
  - `waypoints` `(15,3)`
  - `gps_imu` `(10,)`
  - `traffic_light` `(4,)` (always `[0,0,0,1]` on procedural maps)
  - existing VAE: `vision/vae.py` (latent dim 32), trained by
    `scripts/train_camera_vae.py`; frozen in
    `DriveMindCameraVAEFeatureExtractor`.
  - existing RewardV3 and PPO training/eval plumbing.

The existing VAE, reward framework, route sampling helpers, lidar sensor
wrapper, and PPO pipeline were reused rather than duplicated.

---

## 2. Version-by-version architecture changes

### v6 — VAE reuse + route-aware navigation planner

**Goal:** keep v5 intact and add explicit route-aware features.

New observation key: `navigation_planner` `(11,)` float32:

0. `next_waypoint_forward`
1. `next_waypoint_lateral`
2. `next_waypoint_distance`
3. `target_waypoint_distance` (remaining route distance to destination)
4. `heading_error` (route-relative, wrapped / π)
5. `road_curvature` (signed curvature / 0.2 m⁻¹)
6. `next_turn_distance` (distance to next ≥25° heading change / 60 m)
7. `next_turn_direction`
8. `next_waypoint_valid`
9. `next_turn_valid`
10. `route_valid`

Implementation:

- `environments/navigation_planner.py` — `RoutePlannerExtractor`
- `environments/rl_v6_env.py` — `RLV6Env(RLV5Env)`
- `environments/rl_observation.py` — extracted shared
  `sample_route_geometry()` used by both v5 15-waypoints and v6 planner
- `vision/feature_extractor_v5.py` — optional `planner_dim` parameter;
  `planner_dim=0` preserves exact v5 behavior
- v6 wiring in `training_env.py`, `training/train.py`,
  `evaluation/evaluate_ppo.py`, `training/checkpoint.py`,
  `scripts/train_ppo_v5.py`
- tests: `tests/test_navigation_planner.py`,
  `tests/test_rl_v6_observation.py`, `tests/test_vae_planner_v6.py`,
  `tests/test_v6_wiring.py`
- docs: `docs/navigation_planner_v6.md`

Action space remained `Box(-1,1,(2,),float32)`; v5 checkpoints and v5
`VecNormalize` statistics stayed compatible.

### v7 — lidar + compact obstacle features

**Goal:** target the dominant v6 failure mode (collisions, ~59% of held-out
test failures) with sensor-based obstacle awareness.

New observation keys:

- `lidar` `(60,)` float32 hit fractions in `[0,1]` (reuses v3
  `LidarObservation` contract and `LidarEncoder`)
- `obstacle_features` `(9,)` float32:
  - front/front-left/front-right/rear/all sector clearances
  - front TTC proxy (`front_distance / max(speed,0.1) / 5s`, higher safer)
  - front closing speed from temporal lidar distance difference
  - nearest front obstacle bearing (left-positive)
  - lidar valid flag

Implementation:

- `environments/obstacle_observation.py`
- `environments/lidar.py` — added `perceive()`/`perceive_with_objects()`
- `environments/rl_v7_env.py` — `RLV7Env(RLV6Env)`
- feature extractor optional `lidar_dim=60`, `obstacle_dim=9`
- v7 wiring and validation in training/eval/checkpoint code
- tests: `tests/test_obstacle_observation.py`,
  `tests/test_rl_v7_observation.py`, additions to
  `tests/test_feature_extractor_v7.py`
- docs: `docs/navigation_planner_v7.md`

### v8 — explicit lead-vehicle features + stability/speed reward profile

**Goal:** directly learn to slow/stop for a lead vehicle and reduce speed /
oscillation.

New observation key: `lead_vehicle` `(6,)` float32, extracted from
lidar-detected objects (not privileged state):

0. `lead_exists`
1. `lead_gap` (metres / 50 m; 1.0 when no lead)
2. `lead_closing_speed` (ego approaching lead / 20 m/s, clipped [-1,1])
3. `lead_ttc` (gap / max(closing, 0.1) / 5 s, clipped [0,1]; 1.0 clear)
4. `lead_lateral_offset` (lateral / 2 m, left-positive)
5. `lead_same_lane`

Reward additions in `environments/reward_v3.py` (optional fields default
zero so old v5/v6/v7 configs remain behavior-compatible):

- `yaw_rate_penalty` (default 0; v8 uses 0.05)
- `lead_following_penalty` (default 0; v8 uses 0.35)
- `lead_safe_headway_s` (v8: 2.0 s)
- `lead_min_gap_m` (v8: 4.0 m)
- lead penalty uses 1 s closing-speed projection; yaw rate is tracked in
  `DriveMindEnv` from wrapped heading change / dt and exposed in reward
  breakdown as `reward_yaw_rate` and `reward_lead_following`

v8 reward/stability profile (applied by
`scripts/train_ppo_v5.py --observation-version v8`, existing observation
defaults untouched):

- speed target **20 km/h**, min **15 km/h**, max **25 km/h**
- speed reward 0.10, overspeed penalty **0.75**
- steering smoothness penalty **0.10**, deadband **0.03**
- yaw-rate penalty **0.05**
- lead-following penalty **0.35**, 2 s headway / 4 m gap
- baseline terminal rewards: success 100, out-of-road 20, crash vehicle/object
  30, crash sidewalk 10

Implementation:

- `environments/lead_vehicle_observation.py`
- `environments/rl_v8_env.py` — `RLV8Env(RLV7Env)`; caches lidar payload
  between reward computation and observation construction
- `environments/metadrive_env.py` — `_reward_auxiliary` hook and yaw tracking
- feature extractor optional `lead_dim=6`
- v8 wiring in training/eval/checkpoint code and VecNormalize keys:
  `telemetry, waypoints, gps_imu, traffic_light, navigation_planner,
  obstacle_features, lead_vehicle` (`image` and `lidar` left unnormalized)
- tests: `tests/test_lead_vehicle_observation.py`,
  `tests/test_rl_v8_observation.py`, additions to
  `tests/test_feature_extractor_v7.py`, `tests/test_reward_v3.py`
- docs: `docs/navigation_planner_v8.md`

---

## 3. Tooling and operational changes

- `scripts/train_ppo_v5.py`:
  - added `--observation-version {v5,v6,v7,v8}`
  - added `--resume` to load `final_model.zip`/`final_vecnormalize.pkl`
  - distinct default experiment names for v6/v7/v8
  - v8 stability/lead reward profile applied only for v8
- `scripts/record_policy_video_3d.py`:
  - generic policy video recorder for v5/v6/v7/v8 checkpoints
  - `--camera-view first` (front camera) or `third` (chase camera behind ego)
  - optional speed governor / AEB flags, overlays step/speed/route/actions
- Monitoring workflow used throughout:
  - background training with log files
  - periodic validation monitoring
  - preserve best checkpoint, stop on sustained regression, roll back to best,
    lower LR, resume in a new experiment directory preserving `best/`
  - on one evaluation hang (v6 lr5e5 at 608,256, >90 min active CPU versus
    normal few minutes) the evaluator was killed, the same checkpoint was
    re-evaluated cleanly, and training continued from the verified result.

---

## 4. Experiments and results

### 4.1 v6 initial run (LR 3e-4, boosted RewardV3, gSDE)

Validation seeds `100000..100019`, 20 episodes, deterministic:

| Steps | Success | Route | Length | Reward | Notes |
|---:|---:|---:|---:|---:|---|
| 101,376 | 0% | 43.8% | 201.7 | -60.36 | best of this run |
| 202,752 | 0% | 27.9% | 93.8 | -80.53 | regression |
| 304,128 | 0% | 30.5% | 106.1 | -89.50 | stopped |

Action taken: restored lower baseline RewardV3 scales and resumed from the
101,376 best with lower LR (1e-4).

### 4.2 v6 corrected run (LR 1e-4 baseline rewards, then 5e-5)

| Run | Steps | Success | Route | Length | Reward |
|---|---:|---:|---:|---:|---:|
| lr1e4 | 202,752 | 0% | 32.5% | 105.7 | -6.21 |
| lr1e4 | 304,128 | 0% | 36.2% | 123.7 | +0.85 |
| lr1e4 | 405,504 | 5% | 47.8% | 224.2 | +41.69 |
| lr1e4 | 506,880 | 10% | 53.6% | 246.6 | +48.28 |
| lr1e4 | 608,256 | 10% | 46.6% | 207.3 | +40.24 |
| lr1e4 | 709,632 | 5% | 39.8% | 124.6 | +3.82 |
| lr5e5 cont. | 709,632 | 10% | 52.7% | 262.1 | +56.09 |
| lr5e5 cont. | 811,008 | 15% | 56.1% | 277.5 | +68.49 |
| lr5e5 cont. | **912,384** | **25%** | **65.9%** | 366.9 | +67.17 |
| lr5e5 cont. | 1,001,472 | 10% | 54.1% | 324.2 | +37.73 |

Final model selected: **912,384** best checkpoint.

Held-out final test on seeds `200000..200099` (100 episodes):

- Success **12.0%** (12/100)
- Route **58.5%**
- Mean length 299.7, mean reward +44.20
- Collision 61%, out-of-road 29%

Failure analysis: 59 collisions vs 29 out-of-road vs 12 successes; successful
episodes averaged 6.55 m/s (~23.6 km/h) vs failing episodes 7.7–8.0 m/s
(~28–29 km/h).  This motivated the stability/speed + lead-vehicle work.

### 4.3 Quick no-retraining safety-layer test (v6 best)

On the same 20 validation seeds, the v6 912k best with external speed governor
6.5 m/s and AEB (8 m, 1.5 s TTC):

- **Success 55%** (11/20), route **86.0%**, mean length 614.3
- Collision 20%, out-of-road 25%

This was a diagnostic finding (not the trained policy) and confirmed that
speed control + braking for obstacles is a major lever.

### 4.4 v7 (lidar + obstacle features, LR 1e-4 then 5e-5)

Fresh LR 1e-4 run:

| Steps | Success | Route | Length | Reward |
|---:|---:|---:|---:|---:|
| 101,376 | 0% | 38.5% | 139.6 | +3.70 |
| 202,752 | 0% | 35.4% | 130.2 | +0.80 |
| 304,128 | 0% | 35.6% | 122.0 | -0.31 |
| 405,504 | 0% | 33.8% | 114.6 | -2.10 |

Rolled back to 101,376 best and resumed with LR 5e-5; that continuation was
stopped when v8 development started (no final v7 validation completed).

### 4.5 v8 (lead vehicle + stability/speed profile)

Fresh LR 1e-4 run:

| Steps | Success | Route | Length | Reward | Speed |
|---:|---:|---:|---:|---:|---:|
| 101,376 | 0% | 35.8% | 123.5 | -47.33 | 10.14 m/s |
| **202,752** | **60%** | **83.1%** | **640.8** | **+150.41** | **5.36 m/s** |
| 304,128 | 20% | 67.9% | 293.9 | +9.11 | 8.52 m/s |
| 405,504 | 25% | 62.1% | 270.9 | +22.24 | 8.58 m/s |

Rolled back to 202,752 best; resumed with LR 5e-5:

| Steps | Success | Route | Length | Reward | Speed |
|---:|---:|---:|---:|---:|---:|
| **304,128** | **60%** | **86.1%** | **532.1** | **+145.21** | **6.28 m/s** |
| 405,504 | 15% | 64.2% | 353.5 | +32.75 | 7.39 m/s |
| 506,880 | 50% | 79.9% | 455.6 | +125.83 | 6.64 m/s |
| 608,256 | 25% | 63.9% | 294.0 | +20.30 | 8.20 m/s |

Training was stopped at ~645k after the 608,256 regression (user stop rule).
**Preserved best v8 validation checkpoint: 304,128** (60% success, 86.1% route,
532.1 length, +145.21 reward, 6.28 m/s, 12 success / 6 collision / 2 off-road).

Final 100-episode held-out evaluation of the 304,128 best completed on seeds
`200000..200099`:

- **Success: 55.0%** (55/100)
- **Route completion: 83.1%**
- Mean length: 513.4, mean reward: +131.07
- Mean speed: 6.30 m/s; max speed 13.42 m/s
- Terminations: 55 success, 37 collision, 8 out-of-road

Results are in
`logs/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/final_test/`.

---

## 5. Tests and validation

- Baseline before this work: 475 tests passing.
- After v6/v7/v8 additions and fixes: **514 tests passing**.
- Added unit/integration coverage for:
  - planner features (straight, left/right turns, curvature, heading sign,
    short/missing routes, validation)
  - VAE/feature-extractor fusion and backward passes for v6/v7/v8; v5
    backward compatibility
  - obstacle sector clearances, TTC/closing speed, lidar validity
  - lead-vehicle gap/closing/TTC/lateral/same-lane features
  - reward yaw-rate and lead-following terms
  - real MetaDrive contracts for v5/v6/v7/v8 and VecNormalize keys
  - config/evaluator/checkpoint wiring for v6/v7/v8
- Videos generated under `videos/` with the generic recorder:
  - `ppo_v6_best_912k_3d_seed100003.mp4` (first-person v6)
  - `ppo_v7_latest_304k_3d_seed100004.mp4` (first-person v7)
  - `ppo_v8_best_304k_3d_seed100009.mp4` (first-person v8 success)
  - `ppo_v8_best_304k_3d_third_person_seed100009.mp4` (third-person v8
    success, 98% route)

---

## 6. Known issues and observations

- **Steering/tire oscillation** remains visible in v8 videos.  It is a control
  policy effect from weak smoothness pressure, no steering rate limit, limited
  temporal history, and single-frame control, not a rendering issue.
  Potential next fixes: steering rate/low-pass filter in env, quadratic
  steering/yaw/lateral-jerk penalties, short history of lateral/heading
  errors or latent frames.
- **v5/v6/v7 early runs regressed** under higher LR or initial boosted reward
  scales; best-checkpoint preservation + lower-LR continuation was essential.
- **One evaluation hung** during v6 lr5e5 at 608,256 (>90 min active CPU vs
  normal few minutes); killing and re-running the same checkpoint succeeded.
- **Pre-existing v1–v3 image normalization issue** (4-D image boxes not
  normalized by SB3) was identified during the audit but left unchanged;
  v5–v8 use explicit `/255` scaling in the VAE extractor.
- **Pre-existing v5 bundle issue:** v5 model artifacts reference the VAE
  checkpoint by external relative path; v7/v8 metadata records the contract
  but bundles still rely on the local VAE artifact.
- **v8 final test result:** 55% success / 83.1% route / 513.4 length on
  seeds `200000..200099` (100 episodes); 37 collision, 8 out-of-road.

# PPO v5: pure-RL camera + sensor training in MetaDrive

> **Historical baseline:** this document describes the v5 contract, which was
> later extended by v6 (navigation planner), v7 (lidar/obstacle features), and
> v8 (lead-vehicle features + stability reward profile). See
> [`after_v4_work_log.md`](after_v4_work_log.md) and
> [`navigation_planner_v8.md`](navigation_planner_v8.md) for the active track
> and final results.

[Back to README](../README.md) · [Demo commands](demo_commands.md)

This is the active main track. It trains a PPO policy **directly from simulator
interaction**, with no expert imitation or privileged expert fallback.

## Observation v5

`environments/rl_v5_env.py` and `environments/rl_observation.py` implement:

| Key | Shape | Contents |
|---|---|---|
| `image` | `(84, 84, 3, 1)` uint8 | front RGB camera frame |
| `telemetry` | `(4,)` float32 | speed, steering, yaw rate, acceleration |
| `waypoints` | `(15, 3)` float32 | next 15 route waypoints: forward/scale, lateral/scale, valid |
| `gps_imu` | `(10,)` float32 | route-relative heading/lateral error, route completion, speed, steering, yaw rate, acceleration, last steering/throttle |
| `traffic_light` | `(4,)` float32 | one-hot `[red, yellow, green, unknown]`; constant `unknown` in current procedural maps |

The 15 waypoints are sampled along MetaDrive's selected route at 4–60 m
lookahead.

**Traffic lights are not present in this simulation setup.** `MetaDriveEnv`
registers `PGMapManager` and `PGTrafficManager`, but not MetaDrive's
`ScenarioLightManager` (which is only used by scenario environments).
Consequently `extract_traffic_light` always returns `[0, 0, 0, 1]`
(`unknown`) during the current v5 run, and the red-light penalty in RewardV3
never fires. The 4-d key is a reserved compatibility slot; it carries no
information and should be removed or replaced with real traffic-light
scenarios in a future observation version.

## Reward v3

`environments/reward_v3.py` implements the urban driving objective:

- target speed **25 km/h**, minimum **20 km/h**, maximum **35 km/h**
- positive progress term
- speed-alignment reward peaking at 25 km/h
- lane-keeping, heading-alignment and steering-smoothness penalties
- stopping and overspeed penalties
- red-light / traffic-rule penalty (inactive without traffic lights)
- terminal success bonus and collision / out-of-road penalties

All components are exposed in `info` as `reward_*` fields.

## Network and RL setup

- **VAE:** `vision/vae.py`, convolutional encoder/decoder for 84×84×3 frames,
  latent dimension 32, trained on simulated camera frames.
- **Feature extractor:** `vision/feature_extractor_v5.py` fuses the frozen VAE
  latent with telemetry, 15 waypoints, GPS/IMU and the reserved traffic-light slot.
- **Policy/value networks:** PPO with `400` and `300` hidden layers via
  `policy_network=[400, 300]`, `value_network=[400, 300]`.
- **PPO:** rollout `n_steps=1024`, `n_epochs=10`, batch 512, GPU training.
- **Environment stepping:** MetaDrive physics and camera rendering run on CPU;
  VAE encoding and PPO updates run on CUDA when available. Worker processes
  stay CPU-only.

## Scripts

```bash
# 1. Collect camera frames and train the front-camera VAE
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_camera_vae.py \
  --frames 3000 --episodes 25 --max-steps-per-episode 250 --epochs 4 \
  --output checkpoints/vae_metadrive/vae.pt

# 2. Train pure-RL PPO on observation v5 / reward v3
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_ppo_v5.py \
  --timesteps 1000000 --vae checkpoints/vae_metadrive/vae.pt \
  --experiment-name ppo_v5_camera_vae_rl --num-envs 3

# 3. Evaluate a checkpoint (config snapshot restores v5/VAE/reward settings)
PYTHONPATH=.:metadrive .venv/bin/python -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_v5_camera_vae_rl/final_model.zip \
  --vecnormalize checkpoints/ppo_v5_camera_vae_rl/final_vecnormalize.pkl \
  --config-json checkpoints/ppo_v5_camera_vae_rl/run_config.json \
  --episodes 100 --start-seed 200000 --device cuda
```

Note: `final_model.zip` is published from the best validation checkpoint when the run
completes; during training use `best/best_model.zip` and
`best/best_vecnormalize.pkl`.

## Current status (22 December 2026)

- VAE artifact: `checkpoints/vae_metadrive/vae.pt` (10,000 frames, 8 epochs,
  final reconstruction loss 37.3 summed over 84×84×3; local, gitignored).
- PPO v5 backend benchmark: 3 CPU camera environments sustain ~57–68 env
  steps/s with CUDA policy/VAE updates.
- PPO v5 smoke run: 1,024 environment steps with GPU updates completed
  successfully (`checkpoints/ppo_v5_smoke/`), and the v5 evaluator path was
  verified on 2 episodes.
- Full 1,000,000-step PPO v5 run was historical; the v5 baseline reached best
  validation 0% success / 35.9% route at 405,504 steps. v5 was superseded by the
  v6–v8 track; see [`after_v4_work_log.md`](after_v4_work_log.md) for final results
  (v8 best: 60.0% validation success / 86.1% route; 55.0% held-out test success /
  83.1% route).
- Validation results so far (20 episodes, seeds `100000..100019`):

  | Step | Success | Route completion | Mean episode length | Reward |
  |---:|---:|---:|---:|---:|
  | 101,376 | 0% | 19.4% | 69.5 | -1.38 |
  | 202,752 | 0% | 21.7% | 82.5 | 1.29 |
  | 304,128 | 0% | 27.2% | 87.7 | -3.44 |
  | 405,504 | 0% | **35.9%** | **137.7** | **21.0** |
  | 506,880 | 0% | 27.3% | 96.7 | 2.77 |

  The best-checkpoint selector retains the 405,504-step model. The 506,880
  evaluation is a regression on the 20-episode validation sample; training
  continues.
- No 85% pure-RL result is claimed yet. The earlier v4 result is a separate
  privileged lidar/state imitation experiment documented in
  [`reports/v4_privileged_student.md`](reports/v4_privileged_student.md), not
  part of this pure-RL track.
- Throughput observed: ~24 env steps/s with one CPU camera environment and
  ~60 env steps/s with three; GPU memory used by the policy/VAE was small
  (<0.25 GB).

## Tests

Covered by:

- `tests/test_reward_v3.py`
- `tests/test_rl_v5_observation.py`
- `tests/test_vae_v5.py`
- existing environment/training/evaluation tests

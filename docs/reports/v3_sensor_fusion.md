[Back to README](../../README.md)

# DriveMind status: camera/lidar sensor fusion

> **Latest update:** a learned privileged **v4 lidar/state student** (275-d
> MetaDrive `LidarStateObservation`, no camera) trained with BC + DAgger +
> PPO fine-tuning now reaches **90.0% raw success** and **91.0% with the
> 23 km/h governor** on Test B (seeds 300000..300099, 100 episodes); combined
> governed result over two 100-episode test ranges is **87.0%**. See
> [`v4_privileged_student.md`](v4_privileged_student.md) and the final artifact
> `checkpoints/expert_v4_final/`.
> It is a privileged lidar/state policy, not camera-only. The v3 material
> below is kept as the historical negative result that motivated v4.

This document is a teammate-ready summary of the work done after the v2
camera-only model. It explains the goal, the evaluation protocol, the 85%
reference controller, the v3 sensor-fusion attempt, the results, and the
remaining options.

## 1. Goal

Reach **more than 70% episode success** on held-out MetaDrive scenarios, not
just high route completion. Keep all existing v1/v2 checkpoints, normalization
files, logs, and evaluation results intact.

## 2. Evaluation protocol

- Simulator: MetaDrive 0.4.3, 10 Hz decision interval, 84x84 RGB camera.
- Training seed pool: `4101..14100` (`num_scenarios=10000`).
- Held-out evaluation seeds: `100000..100059`.
- Map region size: `1024` for both training and evaluation.
- Episode horizon: `1500` decisions.
- Success is MetaDrive's `arrive_dest` flag. A high route completion is not
  treated as success.
- Metrics: success rate, route completion, collision rate, out-of-road rate,
  mean/max speed, termination reasons.
- A speed governor is an optional inference-time safety layer. It clips
  throttle/brake above a cap and leaves steering unchanged. It is not part of
  the learned weights.

## 3. Camera-only baseline (v1/v2)

The original DriveMind policy is a PPO `MultiInputPolicy` with:

- a CNN over the uint8 RGB image stack,
- a telemetry encoder,
- a route-waypoint navigation encoder (v2).

The best camera-only v2 checkpoint is:

```
checkpoints/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation/
ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_149994_steps.zip
```

With a 25 km/h (6.94 m/s) governor it reaches about **15-35% success** and
about **60% route completion**, depending on the held-out range. Across two
20-episode ranges the combined success rate is about **25%**. The dominant
failures are collisions and leaving the road. More PPO, safety reward shaping,
lane-centred waypoints, and speed-cap fine-tuning did not close the gap.

Details are in [`v2_camera_only.md`](v2_camera_only.md).

## 4. The 85% reference controller

The strongest controller is **MetaDrive's built-in lidar/state expert** plus a
**23 km/h (6.39 m/s) speed governor**.

| Metric | Value |
|---|---:|
| Route completion | 92.3% |
| Success rate | **85.0%** (51/60) |
| Collision rate | 13.3% |
| Out-of-road rate | 1.7% |
| Mean speed | 6.13 m/s |

Per 20-episode range:

| Seeds | Success | Route | Collision | Off-road |
|---|---:|---:|---:|---:|
| 100000..100019 | 85% | 93.8% | 10% | 5% |
| 100020..100039 | 80% | 89.7% | 20% | 0% |
| 100040..100059 | 95% | 94.1% | 5% | 0% |

**Important caveat:** this is not the camera-only DriveMind policy. It uses
MetaDrive's privileged lidar and a 275-value state observation. It is a
reference controller and a teacher, not a camera-only deliverable.

Reproduce:

```bash
env PYTHONPATH=. .venv/bin/python scripts/evaluate_metadrive_expert.py \
  --episodes 60 \
  --start-seed 100000 \
  --horizon 1500 \
  --map-region-size 1024 \
  --speed-governor-mps 6.39 \
  --output-dir evaluation/results/metadrive_expert_gov23_60ep
```

### Videos

A successful held-out episode from the 85% controller, in two views:

```
evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4   # first-person 3D
evaluation/videos/metadrive_expert_gov23_seed100000.mp4      # top-down
```

- Seed `100000`, 580 steps, success `True`, route completion `98.7%`.
- 3D video: 1280x720, 10 fps, 581 frames, about 58 seconds, 21 MB.
- Top-down video: 960x720, 10 fps, 581 frames, about 58 seconds, 11 MB.
- Both have speed, step, and route overlays. The 3D view is the ego vehicle's
  forward RGB camera; the top-down view is useful for seeing lane and route
  context.

Record them again with:

```bash
PYTHONPATH=. .venv/bin/python scripts/record_expert_video_3d.py --seed 100000
PYTHONPATH=. .venv/bin/python scripts/record_expert_video.py    --seed 100000
```

## 5. v3 sensor fusion

### Observation contract

The opt-in v3 observation adds lidar to the v2 contract:

| Key | Shape | Meaning |
|---|---|---|
| `image` | `(84, 84, 3, 3)` uint8 | RGB camera stack |
| `telemetry` | `(4,)` float32 | speed, steering, lateral offset, heading error |
| `navigation` | `(3, 3)` float32 | three local route waypoints |
| `lidar` | `(60,)` float32 | 60 beams, 50 m, hit fraction in `[0, 1]` |

Lidar convention: `0` means an object at the sensor, `1` means clear within
range. A missing sensor produces an all-clear vector so the camera branch can
still drive.

### Network

`DriveMindSensorFusionFeatureExtractor`:

- image CNN -> 512 features,
- telemetry MLP -> 64,
- navigation MLP -> 64,
- lidar MLP -> 64,
- concatenation in the order image, telemetry, navigation, lidar,
- fusion MLP 704 -> 512 -> 256.

The lidar features are deliberately last. A v3 policy can therefore be
warm-started from the v2 checkpoint: the first three fusion blocks are copied
and the new lidar columns start at zero. The initial v3 policy is numerically
equal to the v2 camera policy; PPO can learn how much to trust lidar.

### Training setup

`scripts/train_sensor_fusion.py` uses:

- v3 observation, v2 reward,
- warm start from the best v2 checkpoint,
- v2 telemetry normalization statistics restored manually (v3 has a different
  observation key set, so `VecNormalize.load()` cannot be used directly),
- 3 environments, 1024 map, horizon 1500,
- 23 km/h target speed, 6.39 m/s training and evaluation governor,
- PPO 1e-4, 512-step rollouts, 3 epochs, entropy 0.01.

### Results

| Run | Step | Success | Route | Collision | Off-road | Mean speed |
|---|---:|---:|---:|---:|---:|---:|
| v3 PPO, no governor | 50k | 0% | 40.4% | 60% | 50% | 12.95 m/s |
| v3 PPO, no governor | 100k | 0% | 29.8% | — | — | — |
| v3 PPO + governor + restored v2 telemetry stats | 50k | 0% | 56.3% | 20% | **95%** | 6.10 m/s |

The governed run fixed the speed but not lane keeping. It left the road in 19
of 20 held-out episodes. The policy was stopped after the 50k evaluation.

### Behaviour cloning from the expert

We also tried supervised learning from the 85% expert:

- collected **40 episodes / 19,900 transitions** with the 23 km/h governor,
- 39/40 episodes successful,
- 33 successful episodes / 17,812 transitions used for training,
- initialized the v3 network from the v2 checkpoint,
- trained the policy mean with MSE to the expert action.

Results after 2 epochs on held-out seeds `100000..100019`:

| Metric | Result |
|---|---:|
| Action MSE | 0.030 |
| Success | **0%** |
| Route completion | 16.8% |
| Out-of-road | 100% |

More epochs plateaued around MSE `0.025`, so the problem is not just
underfitting. The cloned policy makes small averaged steering errors that
compound: it drives slowly and leaves the road. This is the classic
behaviour-cloning distribution-shift problem. It is not yet a usable
sensor-fusion controller.

## 6. What is committed

- `32a7a3f` — opt-in camera+lidar sensor-fusion PPO (v3)
- `7131481` — expert demonstration collection and behaviour cloning

Main files:

- `environments/lidar.py` — 60-beam normalized lidar observation
- `environments/observation.py`, `environments/metadrive_env.py` — v3 wiring
- `vision/lidar_encoder.py`, `vision/fusion_v3.py`,
  `vision/feature_extractor_v3.py` — sensor-fusion network
- `training/warm_start.py` — v2-to-v3 weight copy
- `training/config.py`, `training/train.py`, `training_env.py` — v3 training,
  governor, telemetry-stat warm start
- `evaluation/evaluate_ppo.py` — v3 validation and governor
- `scripts/train_sensor_fusion.py` — v3 PPO run
- `scripts/collect_sensor_fusion_demos.py` — expert demos
- `scripts/train_sensor_fusion_bc.py` — behaviour cloning
- `scripts/record_expert_video.py` — video recorder
- `tests/test_sensor_fusion.py`, `tests/test_speed_governor.py`

The full test suite passed earlier with **441 tests**. The v3 environment test
also passes independently.

## 7. Current conclusion

The 85% target is now achieved by a **learned privileged v4 lidar/state
student** ([`v4_privileged_student.md`](v4_privileged_student.md)): BC + DAgger + PPO fine-tuning reaches
90.0% raw / 91.0% governed success on 100 held-out seeds
(`300000..300099`), and 86.0% on validation (`100000..100099`). The two
100-episode governed test ranges (200k and 300k) combine to 174/200 = 87.0%.
This is not the camera-only or v3 sensor-fusion policy: v4 consumes the
275-d MetaDrive `LidarStateObservation` vector, no RGB camera.

Camera-only v2 remains about 25% success, and pure v3 camera+lidar PPO/BC did
not reach useful held-out success. The remaining realistic paths for a
camera-only model are stronger representation learning / much more compute,
or a camera student distilled with DAgger from the v4 policy; neither is
claimed here.

## 8. Commands

Evaluate the 85% expert:

```bash
env PYTHONPATH=. .venv/bin/python scripts/evaluate_metadrive_expert.py \
  --episodes 60 --start-seed 100000 --speed-governor-mps 6.39
```

Record the expert video:

```bash
PYTHONPATH=. .venv/bin/python scripts/record_expert_video.py --seed 100000
```

Train v3 PPO:

```bash
PYTHONPATH=. .venv/bin/python scripts/train_sensor_fusion.py
```

Collect expert demos:

```bash
PYTHONPATH=. .venv/bin/python scripts/collect_sensor_fusion_demos.py \
  --episodes 40 --output-dir datasets/sensor_fusion_expert
```

Train behaviour cloning:

```bash
PYTHONPATH=. .venv/bin/python scripts/train_sensor_fusion_bc.py \
  --demos-dir datasets/sensor_fusion_expert \
  --output-dir checkpoints/ppo_sensor_fusion_bc \
  --epochs 10 --batch-size 64
```

Evaluate a v3 model:

```bash
.venv/bin/python -m evaluation.evaluate_ppo \
  --model <model.zip> \
  --vecnormalize <vecnormalize.pkl> \
  --episodes 20 \
  --start-seed 100000 \
  --train-start-seed 4101 \
  --train-num-scenarios 10000 \
  --horizon 1500 \
  --observation-version v3 \
  --reward-version v2 \
  --speed-governor-mps 6.39
```

# DriveMind

**A research testbed for vision-based autonomous driving with deep reinforcement learning in MetaDrive.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![MetaDrive](https://img.shields.io/badge/MetaDrive-0.4.3-informational)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1-ee4c2c)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-2ea44f)
![Tests](https://img.shields.io/badge/tests-514%20passing-brightgreen)

DriveMind is a reproducible research framework for training and evaluating driving
policies in the [MetaDrive](https://github.com/metadriverse/metadrive) simulator. It
currently focuses on **end-to-end visual reinforcement learning**: a policy observes
an onboard RGB camera together with compact route/sensor signals and outputs continuous
steering and throttle/brake commands.

The active research direction is **pure-RL PPO (observation v8: VAE + navigation
planner + lidar/obstacle features + lead-vehicle features)** — policies learn
directly from simulator interaction with no expert demonstrations and no teacher
fallback. Earlier v5/v6/v7 pure-RL runs, camera-only, sensor-fusion, and
privileged lidar/state experiments are retained and reported separately for
transparency. See [`docs/after_v4_work_log.md`](docs/after_v4_work_log.md) for the
full v5→v8 engineering log.

> **Status snapshot (26 December 2026).** Observation v8, the stability/speed +
> lead-vehicle reward profile, and held-out evaluation are implemented and covered
> by 514 passing tests. The best v8 checkpoint (304,128 steps) reaches **60.0%
> validation success / 86.1% route** on 20 validation episodes and **55.0% success
> / 83.1% route** on the 100-episode held-out test (`200000..200099`). No 85%
> pure-RL result is claimed. The previously reported 87–90% held-out success
> belongs to a **separate, privileged 275-d lidar/state policy trained with
> behaviour cloning + DAgger + PPO fine-tuning**, not to the camera-based pure-RL
> track. See [Verified results](#verified-results) for the exact distinction.

---

## Highlights

- **Observation v8:** 84×84 front RGB camera frame encoded through a frozen
  convolutional VAE, fused with ego telemetry, 15 route waypoints, GPS/IMU state,
  an 11-d route-aware navigation planner, a 60-beam lidar vector, 9 compact
  obstacle/proximity features, and 6 explicit lead-vehicle features (gap, closing
  speed, TTC, lateral offset, same-lane, exists). v5/v6/v7 remain supported
  historical contracts.
- **Reward v3 stability profile (v8):** urban driving objective targeting
  **20 km/h** within **15–25 km/h** bounds, rewarding progress, speed alignment,
  lane/heading alignment, and smooth control, with stronger steering-smoothness
  (`0.10`), yaw-rate (`0.05`), overspeed (`0.75`), and lead-following (`0.35`,
  2 s headway / 4 m min gap) penalties. Baseline terminal rewards: success 100,
  out-of-road 20, crash 30/30/10. Red-light penalty exists for scenario maps but
  is inactive in current procedural maps.
- **PPO training stack:** Stable-Baselines3 PPO with 400/300 policy and value networks,
  1024-step rollouts, 10 epochs, GPU updates, CPU MetaDrive rendering workers, periodic
  held-out validation, best-checkpoint selection, configuration snapshots, and automatic
  final testing.
- **Honest evaluation:** disjoint training, validation, and held-out test seed ranges;
  deterministic evaluation; route completion, success, collision, off-road, speed,
  episode length, and reward metrics. Evaluation-time speed-governor/AEB layers are
  separately supported but not part of the reported raw v8 policy results.
- **Reproducible engineering:** 514 automated tests, structured documentation, and local
  large artifacts kept Git-ignored.

---

## Active Track: Pure-RL PPO v8

The v8 pipeline trains a PPO policy from scratch using only simulator interaction.

```mermaid
flowchart LR
    A["MetaDrive CPU workers<br/>physics, traffic, rendering"] --> B["Front RGB camera<br/>84x84x3, uint8"]
    A --> C["Telemetry (4)<br/>waypoints (15x3)<br/>GPS/IMU (10)<br/>planner (11)<br/>lidar (60)<br/>obstacles (9)<br/>lead vehicle (6)"]
    B --> D["Frozen VAE encoder<br/>latent dim 32"]
    D --> E["Feature extractor<br/>VAE + state + lidar branches"]
    C --> E
    E --> F["PPO actor-critic<br/>400/300 MLPs on CUDA"]
    F --> G["Continuous action<br/>steering, throttle/brake"]
    G --> A
```

### Observation v8

Implemented in `environments/rl_v8_env.py` and built on v5/v6/v7 wrappers and
extractors (`rl_v5_env.py`, `rl_v6_env.py`, `rl_v7_env.py`, `rl_observation.py`,
`navigation_planner.py`, `obstacle_observation.py`, `lead_vehicle_observation.py`).

| Key | Shape | Description |
|---|---|---|
| `image` | `(84, 84, 3, 1)` uint8 | Front RGB camera frame in `[0, 255]` |
| `telemetry` | `(4,)` float32 | Speed, steering, yaw rate, acceleration |
| `waypoints` | `(15, 3)` float32 | Next 15 route waypoints: forward/100 m, lateral/100 m, valid flag |
| `gps_imu` | `(10,)` float32 | Route-relative heading/lateral error, completion, speed, steering, yaw rate, acceleration, last control |
| `traffic_light` | `(4,)` float32 | One-hot `[red, yellow, green, unknown]`; constant `unknown` in current procedural maps |
| `navigation_planner` | `(11,)` float32 | Next/target waypoint offsets and distance, route heading error, curvature, next-turn distance/direction, validity flags |
| `lidar` | `(60,)` float32 | 360° lidar hit fractions `[0,1]` |
| `obstacle_features` | `(9,)` float32 | Sector clearances, front TTC proxy, closing speed, nearest front bearing, lidar validity |
| `lead_vehicle` | `(6,)` float32 | Lead exists, forward gap, closing speed, TTC, lateral offset, same-lane flag |

v5/v6/v7 remain accepted historical contracts; they are selected with
`--observation-version {v5,v6,v7,v8}`. Detailed contracts and decisions are in
[`docs/navigation_planner_v6.md`](docs/navigation_planner_v6.md),
[`docs/navigation_planner_v7.md`](docs/navigation_planner_v7.md), and
[`docs/navigation_planner_v8.md`](docs/navigation_planner_v8.md).

> **Traffic-light caveat:** MetaDrive's `MetaDriveEnv` procedural maps register map and
> traffic managers but no traffic-light manager (`ScenarioLightManager` is wired only in
> scenario environments). Therefore `extract_traffic_light` returns
> `[0, 0, 0, 1]` (`unknown`) at every step; the 4-d slot carries no useful signal and
> RewardV3's red-light penalty is inactive in this setup.

### Reward v3

Implemented in `environments/reward_v3.py`. The v8 training script applies the
stability/lead-following profile; existing default values remain available for
the historical v5/v6/v7 runs.

- **v8 profile:** target **20 km/h**, min **15 km/h**, max **25 km/h**;
  progress reward gated by lane/heading alignment; triangular speed alignment;
  steering smoothness `0.10` (deadband `0.03`), yaw-rate `0.05`, overspeed
  `0.75`, lead-following `0.35` (2 s headway / 4 m min gap, 1 s closing
  projection); baseline terminal success `100`, out-of-road `20`, crash
  vehicle/object `30`, sidewalk `10`.
- Components are exposed in `info` under `reward_*` keys, including
  `reward_yaw_rate` and `reward_lead_following`.

### Network and training setup

- **VAE:** `vision/vae.py` — convolutional encoder/decoder for 84×84×3 frames, latent
  dimension 32, trained on simulated camera frames and frozen in the policy.
- **Feature extractor:** `vision/feature_extractor_v5.py` — supports optional
  planner (11), lidar (60), obstacle (9), and lead-vehicle (6) dimensions; v5
  behavior uses all zeros for those optional branches.
- **PPO:** Stable-Baselines3, policy/value networks `[400, 300]`, `n_steps=1024`,
  `batch_size=512`, `n_epochs=10`, fresh v8 runs use learning rate `1e-4` and
  lower-LR rollback/continuations use `5e-5`; gSDE enabled in the v5/v6/v7/v8
  training script.
- **Hardware split:** MetaDrive simulation and camera rendering run on CPU worker
  processes; VAE encoding and PPO updates run on CUDA when available (verified on an
  NVIDIA RTX 3050 Laptop GPU, 6 GB).

Detailed notes are in [`docs/ppo_v5_pure_rl.md`](docs/ppo_v5_pure_rl.md) (historical
v5) and [`docs/after_v4_work_log.md`](docs/after_v4_work_log.md) (v5→v8 full log).

---

## Verified results

The table below separates verified completed experiments. All evaluation ranges are
disjoint from the training seed pool (`4101..14100`).

| Track | Observation | Training | Held-out result | Status |
|---|---|---|---|---|
| **Privileged lidar expert** (reference) | 275-d MetaDrive lidar/state | Built-in MetaDrive expert + 23 km/h governor | **85.0%** success (51/60), 92.3% route | Reference teacher, **not learned** |
| **v4 learned student** (exploratory) | 275-d privileged lidar/state, no camera | BC + DAgger from lidar expert + PPO fine-tune | **87.0%** governed combined test (174/200); **90.0%** raw on Test B (100 seeds) | Privileged, imitation-based; separate from pure-RL track |
| **v2 camera-only** (baseline) | RGB stack + telemetry + 3 waypoints | PPO + 25 km/h governor | ~15–35% success (~25% combined across 2×20 ranges), ~60% route | Camera baseline; below target |
| **v3 sensor fusion** (negative result) | RGB + 60-beam lidar + telemetry + waypoints | PPO / BC | 0% success, 56.3% route, 95% off-road (50k governed, 20 episodes) | Did not solve lane keeping |
| **v5 pure-RL** (historical) | Front RGB VAE + telemetry + 15 waypoints + GPS/IMU | PPO from scratch, no expert labels | Best validation 0% success, 35.9% route (405,504 steps, 20 episodes) | Superseded by v6–v8 |
| **v6 pure-RL** (historical) | v5 + 11-d navigation planner | PPO + best-checkpoint/LR rollback | Validation 25% success, 65.9% route (912,384); test 12.0% success, 58.5% route (100 eps) | Superseded by v8 |
| **v8 pure-RL** (active best) | Front RGB VAE + planner + lidar + obstacles + lead vehicle | PPO from scratch, LR 1e-4 → 5e-5 continuation, stability/lead reward profile | Validation **60.0% success, 86.1% route** (304,128); held-out test **55.0% success, 83.1% route** (100 eps, `200000..200099`) | Active best; 37% collision, 8% off-road; below 85% target |

The v8 observation also includes a 4-d `traffic_light` slot, constant `unknown` in
current procedural maps and supplying no learning signal.

### Important distinction

The 85%+ results above come from **privileged lidar/state** policies. The v4 student has
strong held-out performance but was trained by imitating MetaDrive's privileged lidar
expert and consumes a 275-d simulator state vector — it is **not camera-only** and
**not pure RL**. The v8 pure-RL track uses no expert labels; its best held-out result is
**55% success / 83.1% route**, and the 85% target has not yet been demonstrated.

### v8 best validation and held-out test

Validation (20 episodes, seeds `100000..100019`) from the final `lr5e5` continuation of the 304,128 best:

| Environment steps | Success | Route completion | Mean length | Mean reward | Mean speed | Terminations |
|---:|---:|---:|---:|---:|---:|---|
| **304,128 (best)** | **60.0%** | **86.1%** | **532.1** | **+145.21** | **6.28 m/s** | 12 success, 6 collision, 2 off-road |
| 405,504 | 15.0% | 64.2% | 353.5 | +32.75 | 7.39 m/s | 3 success, 16 collision, 1 off-road |
| 506,880 | 50.0% | 79.9% | 455.6 | +125.83 | 6.64 m/s | 10 success, 8 collision, 2 off-road |
| 608,256 | 25.0% | 63.9% | 294.0 | +20.30 | 8.20 m/s | 5 success, 12 collision, 3 off-road |

Training was stopped at ~645k after the 608,256 regression; the best 304,128 checkpoint
was preserved. **Held-out test** on seeds `200000..200099` (100 episodes): **55.0%
success, 83.1% route, 513.4 mean length, +131.07 reward, 6.30 m/s mean speed**;
terminations 55 success, 37 collision, 8 out-of-road.

For reference, the v6 best checkpoint reached validation 25% success / 65.9% route and
test 12% success / 58.5% route. An external speed-governor + AEB diagnostic on the v6
validation set reached 55% success / 86% route; it is not part of the raw v8 policy
result reported above.

---

## Held-out evaluation protocol

- **Training seed pool:** `4101..14100` (`num_scenarios=10000`)
- **Validation seeds (checkpoint selection):** `100000..100019` during training
  (20 episodes; final validation reporting can use `100000..100099`)
- **Held-out test seeds:** `200000..200099` (100 episodes); an optional second test
  range is `300000..300099`
- **Episode horizon:** 1500 decisions (10 Hz decision interval)
- **Map region size:** 1024
- **Scenario mapping:** `metadrive_seed = start_seed + scenario_index`
- **Metrics:** success rate, route completion, collision rate, out-of-road rate, mean/max
  speed, episode length, episode reward, and termination reasons
- Every run saves an effective configuration snapshot (`run_config.json`), checkpoints,
  VecNormalize statistics, and evaluation CSVs/JSON reports.

---

## Repository structure

```text
DriveMind/
├── environments/          # MetaDrive wrappers, observations, rewards, safety layers
│   ├── metadrive_env.py   # Base environment wrapper (v1-v4 support, reward dispatch)
│   ├── rl_v5_env.py       # v5 observation wrapper (camera + sensors)
│   ├── rl_v6_env.py       # v6 wrapper (+ navigation planner)
│   ├── rl_v7_env.py       # v7 wrapper (+ lidar/obstacles)
│   ├── rl_v8_env.py       # v8 active wrapper (+ lead vehicle)
│   ├── navigation_planner.py      # 11-d route-aware planner features
│   ├── obstacle_observation.py    # 9-d lidar obstacle features
│   ├── lead_vehicle_observation.py # 6-d lead-vehicle features
│   ├── rl_observation.py          # v5 waypoints/GPS/traffic-light helpers
│   ├── reward.py                  # RewardV2
│   ├── reward_v3.py               # Urban RewardV3 (v8 stability/lead profile)
│   └── ...
├── vision/                # CNNs, fusion networks, VAE, feature extractors
├── training/              # PPO trainer, configs, checkpoints, warm-start utilities
├── evaluation/            # Held-out evaluation and metrics
├── scripts/               # Training, data collection, evaluation, and video tools
├── tests/                 # 514 automated tests
├── docs/                  # Technical notes, reports, setup guides, and work log
│   ├── after_v4_work_log.md       # Full v5→v8 engineering/experiment log
│   ├── navigation_planner_v6.md   # v6 planner contract
│   ├── navigation_planner_v7.md   # v7 lidar/obstacle contract
│   ├── navigation_planner_v8.md   # v8 lead/stability contract + results
│   ├── ppo_v5_pure_rl.md          # Historical v5 pure-RL reference
│   ├── demo_commands.md           # Reproduction commands
│   ├── windows_setup.md           # One-shot Windows setup
│   ├── reports/                   # v2/v3/v4 and privileged-reference reports
│   └── archive/                   # Historical design notes (superseded)
├── pyproject.toml         # Package metadata and pytest configuration
├── requirements.txt       # Pinned dependencies (PyTorch installed separately)
├── setup_windows.ps1      # Automated Windows environment setup
├── setup_windows.bat      # Windows launcher
├── training_env.py        # Environment factory used by training/evaluation
└── run_simulation.py      # Minimal MetaDrive smoke script
```

Large local outputs (`checkpoints/`, `datasets/`, `logs/`, `bundles/`, `evaluation/results/`,
`videos/`) and the local MetaDrive checkout are Git-ignored.

---

## Installation

### Windows (one-shot)

```powershell
.\setup_windows.bat
```

The script installs `uv`, Python 3.10, a CPU or CUDA PyTorch build, pinned dependencies,
MetaDrive 0.4.3 at commit `fe54b033`, and MetaDrive assets. It applies the local uint8
image-observation patch and runs a smoke test. See
[`docs/windows_setup.md`](docs/windows_setup.md) for options and troubleshooting.

### Linux / WSL

The verified development environment is Linux/WSL with Python 3.10.22 and an NVIDIA RTX
3050 6 GB Laptop GPU. A CPU-only setup also works, but camera rendering is CPU-bound.

```bash
# From the repository root
uv venv --python 3.10
source .venv/bin/activate

# Install PyTorch appropriate for your hardware (CUDA build shown)
uv pip install --torch-backend cu130 torch==2.14.1

# Local MetaDrive checkout at the pinned commit
git clone https://github.com/metadriverse/metadrive.git metadrive
git -C metadrive checkout fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1

# Install pinned dependencies and both packages in editable mode
uv pip install -r requirements.txt
uv pip install --no-deps -e ./metadrive -e .

# Download MetaDrive assets (~170 MB)
python -m metadrive.pull_asset
```

> MetaDrive 0.4.3 needs the local uint8 image-observation patch used by this project.
> On Windows it is applied automatically by `setup_windows.ps1`; Linux/WSL users should
> apply the same patch block from that script to `metadrive/metadrive/obs/image_obs.py`
> before training camera policies.

All commands below are run from the repository root with
`PYTHONPATH=.:metadrive` so the local MetaDrive checkout and DriveMind packages resolve
consistently.

---

## Quickstart

### 1. Train the front-camera VAE

```bash
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_camera_vae.py \
  --frames 10000 --episodes 60 --max-steps-per-episode 300 \
  --epochs 8 --output checkpoints/vae_metadrive/vae.pt
```

### 2. Train pure-RL PPO v8

```bash
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_ppo_v5.py \
  --observation-version v8 \
  --timesteps 1000000 \
  --vae checkpoints/vae_metadrive/vae.pt \
  --experiment-name ppo_v8_camera_vae_planner_lidar_lead \
  --num-envs 3 --n-steps 1024 --batch-size 512 --n-epochs 10 \
  --learning-rate 0.0001 --ent-coef 0.0 \
  --eval-frequency 100000 --checkpoint-frequency 50000 \
  --eval-episodes 20 --test-episodes 100 --seed 4101
```

The v8 profile (target 20 km/h, max 25 km/h, steering/yaw/lead-following penalties)
is applied automatically for `--observation-version v8`. v5/v6/v7 remain available
with the same script.

### 3. Evaluate a v8 checkpoint on held-out seeds

```bash
PYTHONPATH=.:metadrive .venv/bin/python -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/best/best_model.zip \
  --vecnormalize checkpoints/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/best/best_vecnormalize.pkl \
  --config-json checkpoints/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/run_config.json \
  --episodes 100 --start-seed 200000 --device cuda
```

The configuration snapshot restores the v8 observation contract, VAE checkpoint,
RewardV3 settings, normalization, and evaluation settings automatically.

### 4. Run the tests

```bash
PYTHONPATH=.:metadrive .venv/bin/python -m pytest -q tests
```

Expected: all tests pass (514 tests at the time of writing).

---

## Documentation

- [`docs/after_v4_work_log.md`](docs/after_v4_work_log.md) — full v5→v8 changes,
  experiments, results, rollback history, and known issues
- [`docs/navigation_planner_v8.md`](docs/navigation_planner_v8.md) — active v8
  lead-vehicle/stability observation contract and results
- [`docs/navigation_planner_v6.md`](docs/navigation_planner_v6.md) — v6 navigation
  planner contract
- [`docs/navigation_planner_v7.md`](docs/navigation_planner_v7.md) — v7 lidar/obstacle
  contract
- [`docs/ppo_v5_pure_rl.md`](docs/ppo_v5_pure_rl.md) — historical v5 pure-RL baseline
- [`docs/demo_commands.md`](docs/demo_commands.md) — reproduction and demo commands
- [`docs/windows_setup.md`](docs/windows_setup.md) — Windows setup details
- [`docs/reports/v2_camera_only.md`](docs/reports/v2_camera_only.md) — camera-only v2
  baseline
- [`docs/reports/v3_sensor_fusion.md`](docs/reports/v3_sensor_fusion.md) — camera+lidar
  v3 negative result
- [`docs/reports/v4_privileged_student.md`](docs/reports/v4_privileged_student.md) —
  privileged v4 lidar/state learned student (exploratory)
- [`docs/reports/privileged_lidar_expert.md`](docs/reports/privileged_lidar_expert.md) —
  built-in privileged lidar expert reference
- [`docs/archive/`](docs/archive/) — historical design notes retained for provenance

---

## Roadmap and limitations

- **Active best (v8):** 304,128-step checkpoint — 60.0% validation success / 86.1%
  route (20 eps) and 55.0% held-out test success / 83.1% route (100 eps).
- **Next:** reduce remaining 37% collision rate and steering/tire oscillation with
  steering rate limiting / quadratic smoothness / short temporal history; tune
  speed/lead-following reward profile and LR scheduling; evaluate optional
  inference-time speed-governor/AEB safety layers separately; compare PPO with SAC
  and TD3 under the shared protocol.
- **Scope:** simulator-only research (MetaDrive 0.4.3, simplified dynamics/rendering).
  Nothing in this repository is a claim of real-world driving safety.
- **Negative results are reported:** camera-only v2 and camera+lidar v3 did not reach
  the 85% target; v5/v6/v7/v8 progression and rollbacks are retained in
  [`docs/after_v4_work_log.md`](docs/after_v4_work_log.md).

---

## Acknowledgements

- [MetaDrive](https://github.com/metadriverse/metadrive) — driving simulator
- [Gymnasium](https://gymnasium.farama.org/) — environment API
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [PyTorch](https://pytorch.org/) — deep learning framework

## License

No license file is currently included. Licensing terms are unspecified; do not assume
permission to reuse, modify, or redistribute this code until a license is added.

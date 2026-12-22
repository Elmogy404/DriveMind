# DriveMind

**A research testbed for vision-based autonomous driving with deep reinforcement learning in MetaDrive.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![MetaDrive](https://img.shields.io/badge/MetaDrive-0.4.3-informational)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1-ee4c2c)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-2ea44f)
![Tests](https://img.shields.io/badge/tests-473%20passing-brightgreen)

DriveMind is a reproducible research framework for training and evaluating driving
policies in the [MetaDrive](https://github.com/metadriverse/metadrive) simulator. It
currently focuses on **end-to-end visual reinforcement learning**: a policy observes
an onboard RGB camera together with compact route/sensor signals and outputs continuous
steering and throttle/brake commands.

The active research direction is **pure-RL PPO (observation v5)** — policies learn
directly from simulator interaction with no expert demonstrations and no teacher
fallback. Earlier camera-only, sensor-fusion, and privileged lidar/state experiments are
retained and reported separately for transparency.

> **Status snapshot (22 December 2026).** The v5 observation, reward, VAE, PPO training,
> and held-out evaluation pipeline is implemented and covered by 473 passing tests. A
> 1,000,000-step pure-RL PPO training run is in progress; no 85% pure-RL result is
> claimed. The previously reported 87–90% held-out success belongs to a **separate,
> privileged 275-d lidar/state policy trained with behaviour cloning + DAgger + PPO
> fine-tuning**, not to a camera-only pure-RL policy. See [Verified results](#verified-results)
> for the exact distinction.

---

## Highlights

- **Observation v5:** 84×84 front RGB camera frame encoded through a convolutional VAE,
  fused with ego telemetry, 15 route waypoints, and GPS/IMU-style state. The contract
  also includes a 4-d traffic-light slot, but the current procedural `MetaDriveEnv` has
  no traffic lights, so that slot is constant `[0, 0, 0, 1]` (`unknown`).
- **Reward v3:** urban driving objective targeting 25 km/h within 20–35 km/h bounds,
  rewarding progress, speed alignment, lane keeping, heading alignment, and smooth
  control while penalizing stops, overspeed, collisions, and off-road terminations.
  A red-light penalty field exists for scenario maps with lights, but it is inactive
  in the current procedural maps.
- **PPO training stack:** Stable-Baselines3 PPO with 400/300 policy and value networks,
  1024-step rollouts, 10 epochs, GPU updates, CPU MetaDrive rendering workers, periodic
  held-out validation, best-checkpoint selection, configuration snapshots, and automatic
  final testing.
- **Honest evaluation:** disjoint training, validation, and held-out test seed ranges;
  deterministic evaluation; route completion, success, collision, off-road, speed,
  episode length, and reward metrics.
- **Reproducible engineering:** 473 automated tests, structured documentation, and local
  large artifacts kept Git-ignored.

---

## Active Track: Pure-RL PPO v5

The v5 pipeline trains a PPO policy from scratch using only simulator interaction.

```mermaid
flowchart LR
    A["MetaDrive CPU workers<br/>physics, traffic, rendering"] --> B["Front RGB camera<br/>84x84x3, uint8"]
    A --> C["Telemetry (4)<br/>waypoints (15x3)<br/>GPS/IMU (10)<br/>light slot (4; reserved)"]
    B --> D["Frozen VAE encoder<br/>latent dim 32"]
    D --> E["Sensor-fusion feature extractor"]
    C --> E
    E --> F["PPO actor-critic<br/>400/300 MLPs on CUDA"]
    F --> G["Continuous action<br/>steering, throttle/brake"]
    G --> A
```

### Observation v5

Implemented in `environments/rl_v5_env.py` and `environments/rl_observation.py`.

| Key | Shape | Description |
|---|---|---|
| `image` | `(84, 84, 3, 1)` uint8 | Front RGB camera frame in `[0, 255]` |
| `telemetry` | `(4,)` float32 | Speed, steering, yaw rate, acceleration |
| `waypoints` | `(15, 3)` float32 | Next 15 route waypoints: forward/100 m, lateral/100 m, valid flag |
| `gps_imu` | `(10,)` float32 | Route-relative heading/lateral error, completion, speed, steering, yaw rate, acceleration, last control |
| `traffic_light` | `(4,)` float32 | One-hot `[red, yellow, green, unknown]`; constant `unknown` in the current procedural maps |

Waypoints are sampled along MetaDrive's selected route at 4–60 m lookahead.

> **Traffic-light caveat:** MetaDrive's `MetaDriveEnv` procedural maps register map and
> traffic managers but no traffic-light manager (`ScenarioLightManager` is wired only in
> scenario environments). Therefore `extract_traffic_light` returns
> `[0, 0, 0, 1]` (`unknown`) at every step of the current v5 run. The 4-d slot is a
> reserved compatibility field and carries no useful signal yet; the RewardV3 red-light
> penalty is likewise inactive in this setup. It should be removed from the pure-RL
> observation in a future version or replaced with real traffic-light scenarios.

### Reward v3

Implemented in `environments/reward_v3.py`.

- Target speed **25 km/h**, minimum **20 km/h**, maximum **35 km/h**
- Positive route-progress term
- Speed-alignment reward peaking at 25 km/h
- Lane-keeping, heading-alignment, and steering-smoothness penalties
- Stopping and overspeed penalties
- Red-light penalty field (inactive without traffic lights in the current maps)
- Success bonus and terminal collision/off-road penalties

Every component is exposed in `info` under `reward_*` keys for diagnostics.

### Network and training setup

- **VAE:** `vision/vae.py` — convolutional encoder/decoder for 84×84×3 frames, latent
  dimension 32, trained on simulated camera frames.
- **Feature extractor:** `vision/feature_extractor_v5.py` — frozen VAE latent fused with
  telemetry, 15 waypoints, GPS/IMU state, and the reserved traffic-light slot.
- **PPO:** Stable-Baselines3, policy/value networks `[400, 300]`, `n_steps=1024`,
  `batch_size=512`, `n_epochs=10`, learning rate `3e-4`, entropy coefficient `0.001`.
- **Hardware split:** MetaDrive simulation and camera rendering run on CPU worker
  processes; VAE encoding and PPO updates run on CUDA when available (verified on an
  NVIDIA RTX 3050 Laptop GPU, 6 GB).

Detailed notes are in [`docs/ppo_v5_pure_rl.md`](docs/ppo_v5_pure_rl.md).

---

## Verified results

The table below separates verified completed experiments from the ongoing v5 pure-RL
run. All evaluation ranges are disjoint from the training seed pool (`4101..14100`).

| Track | Observation | Training | Held-out result | Status |
|---|---|---|---|---|
| **Privileged lidar expert** (reference) | 275-d MetaDrive lidar/state | Built-in MetaDrive expert + 23 km/h governor | **85.0%** success (51/60), 92.3% route | Reference teacher, **not learned** |
| **v4 learned student** (exploratory) | 275-d privileged lidar/state, no camera | BC + DAgger from lidar expert + PPO fine-tune | **87.0%** governed combined test (174/200); **90.0%** raw on Test B (100 seeds) | Privileged, imitation-based; separate from pure-RL track |
| **v2 camera-only** (baseline) | RGB stack + telemetry + 3 waypoints | PPO + 25 km/h governor | ~15–35% success (~25% combined across 2×20 ranges), ~60% route | Camera baseline; below target |
| **v3 sensor fusion** (negative result) | RGB + 60-beam lidar + telemetry + waypoints | PPO / BC | 0% success, 56.3% route, 95% off-road (50k governed, 20 episodes) | Did not solve lane keeping |
| **v5 pure-RL** (active) | Front RGB VAE + telemetry + 15 waypoints + GPS/IMU | PPO from scratch, no expert labels | Training run in progress; best validation so far at 405,504 steps: **0% success, 35.9% route** (20 episodes) | Ongoing; 1M-step run not yet complete |

The v5 observation dictionary also has a 4-d `traffic_light` slot, but it is constant
`unknown` in current procedural maps and supplies no learning signal.

### Important distinction

The 85%+ results above come from **privileged lidar/state** policies. The v4 student has
strong held-out performance but was trained by imitating MetaDrive's privileged lidar
expert and consumes a 275-d simulator state vector — it is **not camera-only** and
**not pure RL**. The active v5 track uses no expert labels; its 85% target has not yet
been demonstrated.

### v5 pure-RL validation curve (20-episode validation set, seeds 100000..100019)

| Environment steps | Success | Route completion | Mean episode length | Terminations |
|---:|---:|---:|---:|---|
| 101,376 | 0.0% | 19.4% | 69.5 | 20 out-of-road |
| 202,752 | 0.0% | 21.7% | 82.5 | 16 out-of-road, 4 collision |
| 304,128 | 0.0% | 27.2% | 87.7 | 10 out-of-road, 10 collision |
| 405,504 | 0.0% | **35.9%** | **137.7** | 11 out-of-road, 9 collision |
| 506,880 | 0.0% | 27.3% | 96.7 | 13 out-of-road, 7 collision |

Validation performance improved through 405k steps before a sampling dip at 507k; the
best-checkpoint selector retains the 405,504-step model while training continues.

---

## Held-out evaluation protocol

- **Training seed pool:** `4101..14100` (`num_scenarios=10000`)
- **Validation seeds (checkpoint selection):** `100000..100019` during training,
  `100000..100099` for final validation reporting
- **Held-out test seeds:** `200000..200099` (Test A) and `300000..300099` (Test B)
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
│   ├── rl_v5_env.py       # Active v5 observation wrapper (camera + sensors)
│   ├── rl_observation.py  # Waypoint, GPS/IMU, and traffic-light helper
│   ├── reward.py          # RewardV2
│   ├── reward_v3.py       # Active urban RewardV3
│   └── ...
├── vision/                # CNNs, fusion networks, VAE, feature extractors
├── training/              # PPO trainer, configs, checkpoints, warm-start utilities
├── evaluation/            # Held-out evaluation and metrics
├── scripts/               # Training, data collection, evaluation, and video tools
├── tests/                 # 473 automated tests
├── docs/                  # Technical notes, reports, and setup guides
│   ├── ppo_v5_pure_rl.md  # Active v5 pure-RL reference
│   ├── demo_commands.md   # Reproduction commands
│   ├── windows_setup.md   # One-shot Windows setup
│   ├── reports/           # v2/v3/v4 and privileged-reference reports
│   └── archive/           # Historical design notes (superseded)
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

### 2. Train pure-RL PPO v5

```bash
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_ppo_v5.py \
  --timesteps 1000000 \
  --vae checkpoints/vae_metadrive/vae.pt \
  --experiment-name ppo_v5_camera_vae_rl \
  --num-envs 3 --n-steps 1024 --batch-size 512 --n-epochs 10 \
  --learning-rate 0.0003 --ent-coef 0.001 \
  --eval-frequency 100000 --checkpoint-frequency 50000 \
  --eval-episodes 20 --test-episodes 100 --seed 4101
```

Training writes checkpoints, VecNormalize statistics, TensorBoard logs, validation
reports, and the effective `run_config.json` snapshot under
`checkpoints/<experiment>/` and `logs/<experiment>/`.

### 3. Evaluate a checkpoint on held-out seeds

```bash
PYTHONPATH=.:metadrive .venv/bin/python -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_v5_camera_vae_rl/best/best_model.zip \
  --vecnormalize checkpoints/ppo_v5_camera_vae_rl/best/best_vecnormalize.pkl \
  --config-json checkpoints/ppo_v5_camera_vae_rl/run_config.json \
  --episodes 100 --start-seed 200000 --device cuda
```

The configuration snapshot restores the v5 observation contract, VAE checkpoint, RewardV3
settings, normalization, and evaluation settings automatically.

### 4. Run the tests

```bash
PYTHONPATH=.:metadrive .venv/bin/python -m pytest -q tests
```

Expected: all tests pass (473 tests at the time of writing).

---

## Documentation

- [`docs/ppo_v5_pure_rl.md`](docs/ppo_v5_pure_rl.md) — active v5 observation, reward,
  network, training, evaluation, and current status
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

- **Active:** complete the 1M-step v5 pure-RL PPO run, analyze validation curves and
  failure modes, and evaluate the selected checkpoint on the held-out 100-episode test
  sets.
- **Next:** diagnose lane-keeping and exploration failures, tune representation/reward
  design, then compare PPO with SAC and TD3 under the shared protocol.
- **Scope:** simulator-only research (MetaDrive 0.4.3, simplified dynamics/rendering).
  Nothing in this repository is a claim of real-world driving safety.
- **Negative results are reported:** camera-only v2 and camera+lidar v3 did not reach
  the 85% target; they are kept visible rather than omitted.

---

## Acknowledgements

- [MetaDrive](https://github.com/metadriverse/metadrive) — driving simulator
- [Gymnasium](https://gymnasium.farama.org/) — environment API
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [PyTorch](https://pytorch.org/) — deep learning framework

## License

No license file is currently included. Licensing terms are unspecified; do not assume
permission to reuse, modify, or redistribute this code until a license is added.

# Demo and reproduction commands

[Back to README](../README.md)

Run all commands from the repository root. Local artifacts (`checkpoints/`,
`datasets/`, `logs/`, `evaluation/results/`, `videos/`) are Git-ignored; commands that
load an artifact assume it exists locally or has been produced by the preceding steps.

Set the environment once per shell:

```bash
export PYTHONPATH=.:metadrive
PY=.venv/bin/python
```

## 1. Verify the environment and GPU

```bash
$PY - <<'PY'
import torch, stable_baselines3, gymnasium, numpy, cv2, metadrive
print("Python imports OK")
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

Expected on the reference machine: `Torch: 2.14.1+cu130`,
`CUDA available: True`, `GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU`.

If WSL reports that the GPU is blocked by the OS, run `wsl --shutdown` from Windows
PowerShell and reopen WSL.

## 2. Run the automated tests

```bash
$PY -m pytest -q tests
```

Expected: all tests pass (`514 passed` at the time of writing).

Focused VAE/v5/v6/v7/v8/RewardV3 tests:

```bash
$PY -m pytest -q tests/test_vae_v5.py tests/test_rl_v5_observation.py \
  tests/test_reward_v3.py tests/test_rl_v6_observation.py \
  tests/test_rl_v7_observation.py tests/test_rl_v8_observation.py
```

## 3. Pure-RL v8 workflow (active track; v5 baseline retained below)

### 3.0 v8 best result and commands

Best v8 checkpoint: `checkpoints/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/best/`
(304,128 steps) — **60.0% validation success / 86.1% route** (20 episodes) and
**55.0% held-out test success / 83.1% route** (100 episodes, seeds `200000..200099`).

```bash
$PY scripts/train_ppo_v5.py \
  --observation-version v8 \
  --timesteps 1000000 --vae checkpoints/vae_metadrive/vae.pt \
  --experiment-name ppo_v8_camera_vae_planner_lidar_lead \
  --num-envs 3 --n-steps 1024 --batch-size 512 --n-epochs 10 \
  --learning-rate 0.0001 --ent-coef 0.0 \
  --eval-frequency 100000 --checkpoint-frequency 50000 \
  --eval-episodes 20 --test-episodes 100 --seed 4101

$PY -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/best/best_model.zip \
  --vecnormalize checkpoints/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/best/best_vecnormalize.pkl \
  --config-json checkpoints/ppo_v8_camera_vae_planner_lidar_lead_lr5e5/run_config.json \
  --episodes 100 --start-seed 200000 --device cuda
```

v8 applies the stability/speed + lead-vehicle reward profile automatically for
`--observation-version v8`. See [`after_v4_work_log.md`](after_v4_work_log.md) for
the full v5→v8 run history and [`navigation_planner_v8.md`](navigation_planner_v8.md)
for the contract.

### 3.1 Historical v5 baseline workflow (superseded by v8)

#### 3.1.1 Train the front-camera VAE

```bash
$PY scripts/train_camera_vae.py \
  --frames 10000 --episodes 60 --max-steps-per-episode 300 \
  --epochs 8 --output checkpoints/vae_metadrive/vae.pt
```

This collects simulated front-camera frames and trains the 84×84×3 convolutional VAE
(latent dimension 32). The local artifact used for the current PPO run was trained on
10,000 frames for 8 epochs (final loss 37.4, reconstruction 37.3).

#### 3.1.2 Train pure-RL PPO v5 (historical)

```bash
$PY scripts/train_ppo_v5.py \
  --timesteps 1000000 \
  --vae checkpoints/vae_metadrive/vae.pt \
  --experiment-name ppo_v5_camera_vae_rl \
  --num-envs 3 --n-steps 1024 --batch-size 512 --n-epochs 10 \
  --learning-rate 0.0003 --ent-coef 0.001 \
  --eval-frequency 100000 --checkpoint-frequency 50000 \
  --eval-episodes 20 --test-episodes 100 --seed 4101
```

Outputs:

```text
checkpoints/ppo_v5_camera_vae_rl/
  latest_model.zip, latest_vecnormalize.pkl
  best/best_model.zip, best/best_vecnormalize.pkl, best/best_eval_summary.json
  ppo_v5_camera_vae_rl_<steps>_steps.zip + vecnormalize files
  run_config.json
logs/ppo_v5_camera_vae_rl/
  eval/step_<steps>/evaluation_summary.json, evaluation_results.csv, evaluation_report.txt
  final_test/
```

#### 3.1.3 Evaluate a v5 checkpoint on held-out seeds (historical)

```bash
$PY -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_v5_camera_vae_rl/best/best_model.zip \
  --vecnormalize checkpoints/ppo_v5_camera_vae_rl/best/best_vecnormalize.pkl \
  --config-json checkpoints/ppo_v5_camera_vae_rl/run_config.json \
  --episodes 100 --start-seed 200000 --device cuda
```

`run_config.json` restores the v5 observation contract, VAE path, RewardV3 settings,
horizon, and other training-time choices. Use `--start-seed 300000` for Test B.

Historical v5 validation status (20 episodes, seeds `100000..100019`): best checkpoint
at 405,504 steps reached 0% success and 35.9% route completion. The v5 run was
superseded by v6/v7/v8; see [`after_v4_work_log.md`](after_v4_work_log.md) for the
complete run history and final v8 results.

## 4. Privileged v4 lidar/state student (exploratory, separate from pure-RL track)

This is a **privileged 275-d lidar/state** policy trained with behaviour cloning +
DAgger + PPO fine-tuning from MetaDrive's built-in lidar expert. It is **not
camera-only** and is not part of the pure-RL v5 track.

Final held-out result: 87.0% success (174/200) combined over two 100-episode governed
test ranges; 90.0% raw no-governor success on seeds `300000..300099`.

Evaluate the final artifact (if present locally):

```bash
$PY -m evaluation.evaluate_ppo \
  --model checkpoints/expert_v4_final/model.zip \
  --vecnormalize checkpoints/expert_v4_final/vecnormalize.pkl \
  --config-json checkpoints/expert_v4_final/run_config.json \
  --episodes 100 --start-seed 300000 --device cpu
```

Raw policy without the 23 km/h governor:

```bash
$PY -m evaluation.evaluate_ppo \
  --model checkpoints/expert_v4_final/model.zip \
  --vecnormalize checkpoints/expert_v4_final/vecnormalize.pkl \
  --episodes 100 --start-seed 300000 \
  --train-start-seed 4101 --train-num-scenarios 10000 \
  --horizon 1500 --observation-version v4 --reward-version v2 \
  --output-dir evaluation/results/expert_v4_final_test300k_raw \
  --device cpu
```

See [`reports/v4_privileged_student.md`](reports/v4_privileged_student.md) for the full
training pipeline and reproduction commands.

## 5. Privileged lidar expert reference controller

MetaDrive's built-in lidar/state expert with a 23 km/h governor reaches 85.0% success
(51/60) on seeds `100000..100059`:

```bash
$PY scripts/evaluate_metadrive_expert.py \
  --episodes 60 --start-seed 100000 \
  --horizon 1500 --map-region-size 1024 \
  --speed-governor-mps 6.39 \
  --output-dir evaluation/results/metadrive_expert_gov23_60ep
```

This is a **privileged reference teacher**, not the learned DriveMind policy. See
[`reports/privileged_lidar_expert.md`](reports/privileged_lidar_expert.md).

## 6. Optional comparison baselines

Camera-only v2 with 25 km/h governor (expected ~15–35% success depending on the
held-out range):

```bash
$PY -m evaluation.evaluate_ppo \
  --model bundles/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_gov25/model.zip \
  --vecnormalize bundles/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_gov25/vecnormalize.pkl \
  --episodes 20 --start-seed 100000 \
  --train-start-seed 4101 --train-num-scenarios 10000 \
  --horizon 1500 --observation-version v2 --reward-version v2 \
  --speed-governor-mps 6.94 --output-dir logs/instructor_demo_v2
```

v3 camera+lidar sensor fusion 50k governed checkpoint (expected 0% success, ~56% route,
~95% out-of-road):

```bash
$PY -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2_49998_steps.zip \
  --vecnormalize checkpoints/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2_vecnormalize_49998_steps.pkl \
  --episodes 20 --start-seed 100000 \
  --train-start-seed 4101 --train-num-scenarios 10000 \
  --horizon 1500 --observation-version v3 --reward-version v2 \
  --speed-governor-mps 6.39 --output-dir logs/instructor_demo_v3
```

## 7. Record expert reference videos (optional)

```bash
$PY scripts/record_expert_video_3d.py --seed 100000 \
  --output evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4

$PY scripts/record_expert_video.py --seed 100000 \
  --output evaluation/videos/metadrive_expert_gov23_seed100000.mp4
```

These videos show the privileged reference controller, not the learned pure-RL policy.

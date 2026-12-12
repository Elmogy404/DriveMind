# Instructor demo commands

All commands assume the project root and a working GPU. Copy-paste them in order.

## 0. Open the project and check the GPU

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind
export PYTHONPATH=.
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
```

Expected: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` and a small memory value.

If the GPU is blocked with `Failed to initialize NVML: GPU access blocked by the operating system`, open **Windows PowerShell** and run:

```powershell
wsl --shutdown
```

Then reopen WSL and repeat step 0.

---

## 1. Show the 3D video of the 85% controller

The video already exists:

```text
evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4
```

Open it from WSL:

```bash
explorer.exe "$(wslpath -w evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4)"
```

Alternative if a Linux desktop player is configured:

```bash
xdg-open evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4
```

Details to state while it plays:

- Controller: MetaDrive built-in lidar/state expert + 23 km/h speed governor
- Held-out seed: `100000`
- Result: success `True`, route completion `98.7%`, 580 steps
- Video: 1280x720, 10 fps, about 58 seconds
- This is the **85% reference controller**, not the camera-only or sensor-fusion PPO model

There is also a top-down version:

```text
evaluation/videos/metadrive_expert_gov23_seed100000.mp4
```

---

## 2. Fast reproduction: 20 held-out episodes

This should take a few minutes.

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind
export PYTHONPATH=.

.venv/bin/python scripts/evaluate_metadrive_expert.py \
  --episodes 20 \
  --start-seed 100000 \
  --horizon 1500 \
  --map-region-size 1024 \
  --speed-governor-mps 6.39 \
  --output-dir evaluation/results/instructor_demo_20
```

Expected for seeds `100000..100019`:

| Metric | Value |
|---|---:|
| Success | 85% |
| Route completion | 93.8% |
| Collision | 10% |
| Off-road | 5% |

Print the report:

```bash
cat evaluation/results/instructor_demo_20/evaluation_report.txt
```

---

## 3. Full reproduction: 60 held-out episodes (the 85% result)

This takes longer, roughly 10-15 minutes.

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind
export PYTHONPATH=.

.venv/bin/python scripts/evaluate_metadrive_expert.py \
  --episodes 60 \
  --start-seed 100000 \
  --horizon 1500 \
  --map-region-size 1024 \
  --speed-governor-mps 6.39 \
  --output-dir evaluation/results/instructor_demo_60
```

Expected:

| Metric | Value |
|---|---:|
| Success | 85.0% (51/60) |
| Route completion | 92.3% |
| Collision | 13.3% |
| Off-road | 1.7% |
| Mean speed | 6.13 m/s |

Print the report:

```bash
cat evaluation/results/instructor_demo_60/evaluation_report.txt
```

Show the per-episode results:

```bash
column -s, -t < evaluation/results/instructor_demo_60/evaluation_results.csv | head -20
```

---

## 4. Re-record the 3D video

Only needed if the video file is missing or you want a fresh recording.

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind
export PYTHONPATH=.

.venv/bin/python scripts/record_expert_video_3d.py \
  --seed 100000 \
  --output evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4
```

Expected last line:

```text
Recorded 3D seed=100000 steps=580 success=True route=0.987 ...
```

Re-record the top-down version:

```bash
.venv/bin/python scripts/record_expert_video.py \
  --seed 100000 \
  --output evaluation/videos/metadrive_expert_gov23_seed100000.mp4
```

---

## 5. Optional comparison: camera-only v2 model

This is the camera-only checkpoint with its 25 km/h governor. It is much weaker than the expert.

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind

.venv/bin/python -m evaluation.evaluate_ppo \
  --model bundles/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_gov25/model.zip \
  --vecnormalize bundles/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_gov25/vecnormalize.pkl \
  --episodes 20 \
  --start-seed 100000 \
  --train-start-seed 4101 \
  --train-num-scenarios 10000 \
  --horizon 1500 \
  --observation-version v2 \
  --reward-version v2 \
  --speed-governor-mps 6.94 \
  --output-dir logs/instructor_demo_v2
```

Expected: about **15-35% success** and roughly **60% route completion**, depending on the held-out range.

Print the summary:

```bash
cat logs/instructor_demo_v2/evaluation_report.txt
```

---

## 6. Optional comparison: v3 camera+lidar sensor-fusion PPO

This is the 50k-step governed v3 run. It did **not** solve lane keeping.

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind

.venv/bin/python -m evaluation.evaluate_ppo \
  --model checkpoints/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2_49998_steps.zip \
  --vecnormalize checkpoints/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2/ppo_sensor_fusion_uint8_3env_1024_rewardv2_nav_govtrain23_run2_vecnormalize_49998_steps.pkl \
  --episodes 20 \
  --start-seed 100000 \
  --train-start-seed 4101 \
  --train-num-scenarios 10000 \
  --horizon 1500 \
  --observation-version v3 \
  --reward-version v2 \
  --speed-governor-mps 6.39 \
  --output-dir logs/instructor_demo_v3
```

Expected: **0% success**, about **56% route completion**, and **95% out-of-road** terminations.

Print the summary:

```bash
cat logs/instructor_demo_v3/evaluation_report.txt
```

---

## 7. Run the tests

Quick sensor-fusion and governor tests:

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind
export PYTHONPATH=.

.venv/bin/python -m pytest \
  tests/test_sensor_fusion.py \
  tests/test_speed_governor.py \
  -q
```

Full suite:

```bash
.venv/bin/python -m pytest tests -q
```

Expected: **441 passed** for the full suite.

---

## 8. Files to show if asked

```bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind

sed -n '1,120p' HIGH_SUCCESS_CONTROLLER.md
sed -n '1,160p' SENSOR_FUSION_STATUS.md
```

Key paths:

```text
HIGH_SUCCESS_CONTROLLER.md                 # 85% controller details
SENSOR_FUSION_STATUS.md                    # full teammate briefing
evaluation/videos/metadrive_expert_gov23_seed100000_3d.mp4
evaluation/results/instructor_demo_20/
evaluation/results/instructor_demo_60/
scripts/evaluate_metadrive_expert.py
scripts/record_expert_video_3d.py
scripts/record_expert_video.py
scripts/train_sensor_fusion.py
scripts/collect_sensor_fusion_demos.py
scripts/train_sensor_fusion_bc.py
```

---

## 9. One-paragraph explanation for the instructor

The 85% result comes from MetaDrive's built-in lidar/state expert with a 23 km/h speed governor, evaluated on 60 held-out seeds. The camera-only DriveMind PPO model reaches about 15-35% success depending on the held-out range. I implemented an opt-in v3 camera+lidar fusion network and trained it with PPO and behaviour cloning from the expert, but it has not reached 70% yet: the 50k governed PPO run reached 0% success with 95% out-of-road terminations, and short behaviour cloning also failed to keep the car on the road. The next planned step is DAgger or a hybrid lidar-expert safety arbiter.

---

## 10. Troubleshooting

**GPU blocked**

Run in Windows PowerShell:

```powershell
wsl --shutdown
```

Then reopen WSL and repeat step 0.

**Video file not found**

Re-record it with step 4, or check:

```bash
ls -lh evaluation/videos/
```

**Evaluation output already exists**

The scripts overwrite their output directory. Use a new `--output-dir` name if you want to preserve an old run.

**`explorer.exe` does not open**

Use the full Windows path:

```bash
explorer.exe "$(wslpath -w evaluation/videos)"
```

Then double-click the MP4.

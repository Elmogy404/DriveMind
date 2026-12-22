[Back to README](../../README.md)

# Learned v4 lidar/state student (85%+ target)

## What this model is — and is not

- **Learned policy:** SB3 `PPO` `MlpPolicy` with two 256-unit tanh hidden
  layers, trained in two stages:
  1. supervised behaviour cloning + DAgger from MetaDrive's built-in lidar
     expert (`metadrive/examples/ppo_expert`), and
  2. PPO fine-tuning with DriveMind reward v2 on the v4 environment.
- **Observation:** the privileged **275-d MetaDrive `LidarStateObservation`**
  vector (240 lidar rays + ego state + 10 navigation values + 4 surrounding
  vehicles), with the same `obs_correction` applied by the expert. No RGB
  camera is used.
- **Not camera-only:** this is a privileged lidar/state policy, not an
  end-to-end camera policy. Camera-only PPO v1/v2 remains an experimental
  baseline (~25% held-out success).
- **Speed governor:** most reported tables use an external 23 km/h
  (6.39 m/s) speed governor in the evaluator. It is a safety layer, not part
  of the network weights. We also report a **raw no-governor** evaluation
  below.
- **Not the expert weights:** the student network is trained from data and
  PPO updates; it does not call or copy the MetaDrive expert at inference.

## Final artifact

Local artifacts (ignored by git, reproducible from the commands below):

```
checkpoints/expert_v4_final/
  model.zip             # SB3 PPO policy (2x256 tanh)
  vecnormalize.pkl      # Box(275) observation normalization statistics
  run_config.json       # effective training/evaluation config snapshot
  metadata.json         # provenance, training and evaluation results
  bc_summary.json
  finetune_summary.json
bundles/drivemind_expert_v4_final/
  model.zip
  vecnormalize.pkl
  run_config.json
  metadata.json
```

Selected checkpoint: best validation checkpoint from the PPO fine-tune run
(`checkpoints/expert_v4_ppo_ft_d2/best/`), at 52,224 PPO fine-tune steps after
BC/DAgger.

## Held-out results

Validation seeds were used for checkpoint selection. Both test seed ranges
are disjoint from training (`4101..14100`) and validation
(`100000..100099`); both are reported to show sampling variation.

| Split | Seeds | Episodes | Success | Route completion | Collision | Out-of-road | Mean speed | Governor |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Validation | 100000..100099 | 100 | **86.0%** (86) | 92.1% | 12.0% | 2.0% | 6.01 m/s | 6.39 m/s |
| Test A | 200000..200099 | 100 | **83.0%** (83) | 91.3% | 14.0% | 3.0% | 6.04 m/s | 6.39 m/s |
| Test B | 300000..300099 | 100 | **91.0%** (91) | 92.4% | 8.0% | 1.0% | 6.03 m/s | 6.39 m/s |
| **Test A + B combined** | 200000..200099 + 300000..300099 | **200** | **87.0%** (174) | **91.8%** | **11.0%** | **2.0%** | — | 6.39 m/s |
| **Test B, raw policy** | 300000..300099 | 100 | **90.0%** (90) | 91.8% | 9.0% | 1.0% | 6.09 m/s | **none** |

For context, the built-in MetaDrive lidar expert evaluated on Test A
(200000..200099, governed) reaches 86.0% success / 92.0% route / 10.0%
collision / 4.0% out-of-road. The learned student matches the teacher on
validation and Test B while Test A is a harder sample; the combined
governed test result is 87.0% success over 200 episodes.

### Raw policy without the speed governor

On Test B (300000..300099), the learned network alone — deterministic action
mean clipped to `[-1, 1]`, **no speed governor and no safety shield** — gets
**90.0% success** and 91.8% route completion. This is the cleanest evidence
that the learned weights themselves meet the 85% target; the governor adds
one success on that split (91.0%).

## Training data and pipeline

1. Collect 275-d corrected expert observations + governed expert actions:
   `scripts/collect_expert_demos_v4.py` — 120 episodes / 62,727 transitions
   (103 successful).
2. Behaviour cloning: `scripts/train_expert_bc_v4.py` — 2x256 tanh actor,
   MSE on action mean, normalized 275-d Box observations (`VecNormalize`
   with `norm_obs_keys=None`).
3. DAgger rounds: `scripts/collect_dagger_v4.py` (student rollout, expert
   labels at visited states). The selected pre-PPO student (`bc_d2`) used
   **2 DAgger rounds** of 60 episodes (33,389 / 31,194 transitions), combined
   with the 120 expert episodes for 127,310 transitions. Additional DAgger
   rounds (32,881 transitions, including a noise/perturbation round) were
   collected for later ablation models but were not used by the selected
   checkpoint.
4. PPO fine-tuning: `scripts/finetune_expert_v4_ppo.py` — initialized from
   the BC/DAgger student, 3 environments, 200,000 requested steps, reward
   v2, validation selection using seeds `100000..100039`; the best checkpoint
   was at 52,224 steps (validation route improved and collisions reduced).

The hand-coded collision shield in `environments/safety.py` was explored as
an optional DAgger relabelling teacher and is **not** used in the final
reported policy results; the raw row above uses only the learned network.

## Reproduction

Set `PYTHONPATH=.:metadrive` and use `.venv/bin/python`.

```bash
# 1) Collect expert demos (optional; datasets/ is local)
PYTHONPATH=.:metadrive .venv/bin/python scripts/collect_expert_demos_v4.py \
  --episodes 120 --seed 4242 --output-dir datasets/expert_v4

# 2) Behaviour cloning
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_expert_bc_v4.py \
  --data-dirs datasets/expert_v4 --output-dir checkpoints/expert_v4_bc1 \
  --epochs 25 --batch-size 512 --learning-rate 0.001 --seed 123 --device cpu

# 3) DAgger collection (repeat with different seeds/dirs)
PYTHONPATH=.:metadrive .venv/bin/python scripts/collect_dagger_v4.py \
  --model checkpoints/expert_v4_bc1/bc_model.zip \
  --vecnormalize checkpoints/expert_v4_bc1/vecnormalize.pkl \
  --output-dir datasets/expert_v4_dagger1 --prefix dagger1 \
  --episodes 60 --seed 321 --device cpu

# 4) Combined BC/DAgger training (see checkpoints/expert_v4_bc_d2 for the
#    selected pre-PPO student)
PYTHONPATH=.:metadrive .venv/bin/python scripts/train_expert_bc_v4.py \
  --data-dirs datasets/expert_v4 datasets/expert_v4_dagger1 \
    datasets/expert_v4_dagger2 --include-failures \
  --output-dir checkpoints/expert_v4_bc_d2 --epochs 180 \
  --batch-size 512 --learning-rate 0.001 --seed 789 --device cpu

# 5) PPO fine-tune and validation selection
PYTHONPATH=.:metadrive .venv/bin/python scripts/finetune_expert_v4_ppo.py \
  --bc-model checkpoints/expert_v4_bc_d2/bc_model.zip \
  --bc-vecnormalize checkpoints/expert_v4_bc_d2/vecnormalize.pkl \
  --output-dir checkpoints/expert_v4_ppo_ft_d2 \
  --total-timesteps 200000 --chunk-timesteps 50000 --num-envs 3 \
  --eval-episodes 40 --n-steps 1024 --batch-size 256 --n-epochs 3 \
  --learning-rate 0.00003 --ent-coef 0.0 --log-std -1.8 \
  --seed 321 --device cpu --skip-final-test

# 6) Final evaluations (raw without governor shown last)
PYTHONPATH=.:metadrive .venv/bin/python -m evaluation.evaluate_ppo \
  --model checkpoints/expert_v4_final/model.zip \
  --vecnormalize checkpoints/expert_v4_final/vecnormalize.pkl \
  --config-json checkpoints/expert_v4_final/run_config.json \
  --episodes 100 --start-seed 300000 \
  --output-dir evaluation/results/expert_v4_final_test300k \
  --device cpu

PYTHONPATH=.:metadrive .venv/bin/python -m evaluation.evaluate_ppo \
  --model checkpoints/expert_v4_final/model.zip \
  --vecnormalize checkpoints/expert_v4_final/vecnormalize.pkl \
  --episodes 100 --start-seed 300000 \
  --train-start-seed 4101 --train-num-scenarios 10000 \
  --horizon 1500 --observation-version v4 --reward-version v2 \
  --output-dir evaluation/results/expert_v4_final_test300k_raw \
  --device cpu
```

Evaluation result directories (local):

```
evaluation/results/expert_v4_ppo_ft_d2_best_val100/
evaluation/results/expert_v4_ppo_ft_d2_best_test100/
evaluation/results/expert_v4_ppo_ft_d2_best_test300k_100/
evaluation/results/expert_v4_ppo_ft_d2_best_raw_test300k_100/
```

## Limitations

- Privileged observation (lidar + simulator state/navigation); not camera-only
  and not transferable directly to a real vehicle without additional sensors.
- Simulator-only MetaDrive 0.4.3 result (10 Hz, 1024 map region, horizon 1500,
  training seed pool 4101..14100); no claim of real-world safety.
- Success varies across 100-episode seed samples (83% on 200k range vs 91% on
  300k range); the combined 200-episode result is 87.0%.
- The 23 km/h governor is an external safety layer in the governed table;
  the raw policy result on Test B is reported separately.
- SAC/TD3 and camera-only 85% targets were not achieved; camera-only results
  are documented in [`v2_camera_only.md`](v2_camera_only.md) and
  [`v3_sensor_fusion.md`](v3_sensor_fusion.md).

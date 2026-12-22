[Back to README](../../README.md)

# Final v2 camera-only model selection

## Selected artifact

**Model:** `checkpoints/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_149994_steps.zip`

**Normalization:** `..._vecnormalize_149994_steps.pkl`

**Bundle:** `bundles/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_gov25/`

**Inference safety layer:** throttle/brake speed governor, cap **25 km/h (6.94 m/s)**.
Steering is passed through unchanged. The governor is not part of the trained
weights and is applied by the evaluator with `--speed-governor-mps 6.94`.

The governor is the key improvement. The raw checkpoint drives at about
42 km/h, leaves the road often, and succeeds rarely. Capping speed makes the
same policy materially better without retraining.

## 20-episode held-out results (seeds 100000..100019)

| Policy | Route completion | Success | Collision | Off-road | Mean speed |
|---|---:|---:|---:|---:|---:|
| v1 baseline | 29.8% | 0% | 0% | 55% | 0.94 m/s |
| first v2 run, selected best (50k) | 31.3% | 0% | 50% | 55% | 12.27 m/s |
| raw v2 150k checkpoint | 32.0% | 5% | 35% | 70% | 11.57 m/s |
| v2 150k + governor 20 km/h | 57.2% | 15% | 15% | 65% | 5.15 m/s |
| v2 150k + governor 24 km/h | 64.5% | 20% | 30% | 50% | 6.11 m/s |
| **v2 150k + governor 25 km/h** | **60.6%** | **15%** | 40% | 40% | 6.09 m/s |
| v2 150k + governor 30 km/h | 55.5% | 15% | 45% | 50% | 7.67 m/s |

## Validation on a second held-out range (seeds 100020..100039)

| Governor cap | Route completion | Success | Collision | Off-road | Mean speed |
|---|---:|---:|---:|---:|---:|
| 22 km/h | 54.3% | 20% | 15% | 55% | 4.89 m/s |
| 24 km/h | 57.0% | 20% | 30% | 25% | 5.12 m/s |
| **25 km/h** | **61.6%** | **35%** | **15%** | 40% | 5.90 m/s |

Across both 20-episode ranges, the 25 km/h cap has the best combined success
rate (25%) and the highest combined route completion (61.1%), with 27.5%
collisions (11/40) and 40% off-road terminations. The single-range 24 km/h peak did not
reproduce, so 25 km/h was selected.

Note on artifact naming: the selected weights are the 149,994-step checkpoint
listed above, not `final_model.zip` or `best_model.zip` (those are the
earlier 50k artifacts and were not selected).

## Reproduce the final evaluation

```bash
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
  --device cuda
```

Raw evaluation results are stored under:

```
logs/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation/analysis/final_governor_sweep/
```

## What was tried and rejected

- **Lane-centred navigation waypoints**: helped a hand controller but hurt the
  learned PPO policy (raw 150k route 27.7%, success 0% versus 32.0%/5% with
  road-centre waypoints). Reverted.
- **Fine-tuning the existing policy with safety/speed rewards**: the policy
  stayed above 40 km/h and did not improve. Rejected.
- **Fresh from-scratch speed-capped runs**: reached about 30% route completion
  after 100k steps and did not beat the raw 150k checkpoint. Stopped early.
- **Reward fixes retained in code**: the v2 lane penalty now measures the ego
  lane, and progress reward saturates at the target speed instead of 2× target.
  These improve future training but do not alter inference of the selected
  checkpoint.

The v1 baseline and the first v2 artifacts were left untouched. The selected
bundle is a new path and the original 150k checkpoint is still in place.

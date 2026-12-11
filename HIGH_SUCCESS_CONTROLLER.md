# Controller above 70% success

## Result

MetaDrive's built-in lidar expert plus a **23 km/h (6.39 m/s) speed governor**
reaches **85% success over 60 held-out episodes** (seeds `100000..100059`).

| Metric | Value |
|---|---:|
| Route completion | 92.3% |
| Success rate | **85.0%** (51/60) |
| Collision rate | 13.3% |
| Off-road rate | 1.7% |
| Mean speed | 6.13 m/s |

Per 20-episode range:

| Seeds | Success | Route | Collision | Off-road |
|---|---:|---:|---:|---:|
| 100000..100019 | 85% | 93.8% | 10% | 5% |
| 100020..100039 | 80% | 89.7% | 20% | 0% |
| 100040..100059 | 95% | 94.1% | 5% | 0% |

## Important caveat

This is **not the camera-only DriveMind PPO model**. It is MetaDrive's
privileged lidar/state expert (`metadrive/examples/ppo_expert`). It uses lidar
and a 275-value state observation that the camera policy does not receive.

The camera-only v2 PPO model with a 25 km/h governor reaches only 15–35%
success depending on the held-out range. More PPO training and fine-tuning did
not close that gap.

## Reproduce

```bash
env PYTHONPATH=. .venv/bin/python scripts/evaluate_metadrive_expert.py \
  --episodes 60 \
  --start-seed 100000 \
  --horizon 1500 \
  --map-region-size 1024 \
  --speed-governor-mps 6.39 \
  --output-dir evaluation/results/metadrive_expert_gov23_60ep
```

Results from this run are in `evaluation/results/metadrive_expert_gov23_60ep/`.

## Camera-only path

If the deliverable must remain camera-only, the next step is to distil this
expert into the v2 camera policy:

1. Collect `(camera observation, expert action)` pairs across many scenarios.
2. Behaviour-clone the PPO policy head, then fine-tune with PPO.
3. Evaluate on held-out seeds and keep the speed governor.

That is a new training run and is not yet done.

[Back to README](../README.md)

# Privileged MetaDrive lidar expert controller above 70% success

> **Privileged reference, not a camera-only learned policy.** This result uses
> MetaDrive's built-in lidar/state expert (`metadrive/examples/ppo_expert`),
> which consumes a 275-value lidar + state vector. It is the teacher for the
> learned v4 student documented in [`v4_privileged_student.md`](v4_privileged_student.md)
> and [`v3_sensor_fusion.md`](v3_sensor_fusion.md).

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

## Camera-only path and learned v4 student

The camera-only v2 PPO model remains at ~25% held-out success even with the
speed governor. The privileged 275-d expert has since been distilled into a
separate **learned v4 lidar/state student** (an MLP trained by behaviour
cloning + DAgger on the exact same 275-d observation contract). That student
is documented in [`v4_privileged_student.md`](v4_privileged_student.md); it is still **not camera-only** and
must be reported separately from camera-only v1/v2/v3 baselines.

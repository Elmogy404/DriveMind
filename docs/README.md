# DriveMind Documentation

[Back to README](../README.md)

## Active research track

- [`navigation_planner_v8.md`](navigation_planner_v8.md) — active v8 observation:
  explicit lead-vehicle features, stability/speed reward profile, and results.
- [`navigation_planner_v7.md`](navigation_planner_v7.md) — observation v7
  lidar and compact obstacle/proximity features.
- [`navigation_planner_v6.md`](navigation_planner_v6.md) — observation v6
  route-aware navigation planner features and VAE reuse.
- [`after_v4_work_log.md`](after_v4_work_log.md) — consolidated record of
  v5→v8 architecture changes, experiments, results, fixes, and known issues.
- [`ppo_v5_pure_rl.md`](ppo_v5_pure_rl.md) — historical v5 observation, RewardV3,
  VAE, PPO baseline (superseded by v6–v8).

## Guides

- [`demo_commands.md`](demo_commands.md) — verification, training, evaluation,
  and demo commands from the repository root.
- [`windows_setup.md`](windows_setup.md) — one-shot Windows setup and
  troubleshooting.

## Experiment reports

- [`reports/v2_camera_only.md`](reports/v2_camera_only.md) — camera-only v2 PPO
  baseline with speed governor.
- [`reports/v3_sensor_fusion.md`](reports/v3_sensor_fusion.md) — camera + 60-beam
  lidar sensor-fusion experiment (negative result).
- [`reports/v4_privileged_student.md`](reports/v4_privileged_student.md) —
  exploratory privileged 275-d lidar/state student trained with behaviour cloning
  + DAgger + PPO fine-tuning.
- [`reports/privileged_lidar_expert.md`](reports/privileged_lidar_expert.md) —
  built-in MetaDrive lidar expert reference controller.

## Archive

- [`archive/`](archive/) — historical design notes and early interface drafts,
  retained for provenance and superseded by the current source and README.

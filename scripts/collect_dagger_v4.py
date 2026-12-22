"""Collect DAgger data for the v4 lidar/state student.

The student drives the environment; at every visited state the privileged
MetaDrive expert supplies the target action.  This corrects the distribution
shift of pure behaviour cloning.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environments import DriveMindEnv
from environments.safety import apply_collision_shield
from evaluation.evaluate_ppo import apply_speed_governor
from metadrive.examples import expert
from training.expert_imitation import load_box_normalizer, normalize_obs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vecnormalize", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/expert_v4_dagger"),
    )
    parser.add_argument("--prefix", default="dagger")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--start-seed", type=int, default=4101)
    parser.add_argument("--num-scenarios", type=int, default=10_000)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--map-region-size", type=int, default=1024)
    parser.add_argument("--speed-governor-mps", type=float, default=6.39)
    parser.add_argument(
        "--action-noise",
        type=float,
        default=0.0,
        help="Optional Gaussian noise added to student rollout actions to visit recovery states.",
    )
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument(
        "--teacher-safety-rule",
        action="store_true",
        help="Apply the hand-coded collision shield to the expert teacher action.",
    )
    parser.add_argument(
        "--rollout-safety-rule",
        action="store_true",
        help="Apply the collision shield to the student action during rollout.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mean, var, clip_obs, epsilon = load_box_normalizer(args.vecnormalize)
    model = PPO.load(str(args.model), device=args.device or "cpu")
    model.policy.set_training_mode(False)

    rng = np.random.default_rng(args.seed)
    pool = int(args.num_scenarios)
    if args.episodes <= pool:
        scenario_indices = rng.choice(pool, size=args.episodes, replace=False)
    else:
        scenario_indices = rng.integers(0, pool, size=args.episodes)

    env = DriveMindEnv(
        {
            "num_scenarios": args.num_scenarios,
            "start_seed": args.start_seed,
            "map_region_size": args.map_region_size,
            "horizon": args.horizon,
        },
        reward_version="v2",
        expert_observation=True,
        speed_governor_mps=args.speed_governor_mps,
    )

    total_steps = 0
    successes = 0
    teacher_action_sum = np.zeros(2, dtype=np.float64)
    started = time.time()
    try:
        for episode in range(args.episodes):
            scenario_index = int(scenario_indices[episode])
            obs, _info = env.reset(
                seed=args.start_seed + scenario_index,
                options={"scenario_index": scenario_index},
            )
            observations = []
            teacher_actions = []
            student_actions = []
            shield_flags = []
            steps = 0
            while True:
                normalized = normalize_obs(
                    np.asarray(obs, dtype=np.float32).reshape(1, -1),
                    mean,
                    var,
                    clip_obs=clip_obs,
                    epsilon=epsilon,
                )
                student_action, _ = model.predict(
                    normalized,
                    deterministic=True,
                )
                student_action = np.clip(
                    np.asarray(student_action, dtype=np.float32).reshape(-1),
                    -1.0,
                    1.0,
                )
                if student_action.shape != (2,):
                    raise RuntimeError(
                        f"Student returned action shape {student_action.shape}, expected (2,)."
                    )
                if args.action_noise > 0.0:
                    student_action = np.clip(
                        student_action
                        + rng.normal(0.0, args.action_noise, size=2).astype(
                            np.float32
                        ),
                        -1.0,
                        1.0,
                    )

                teacher_action = np.clip(
                    np.asarray(
                        expert(env._env.agent, deterministic=True),
                        dtype=np.float32,
                    ).reshape(-1),
                    -1.0,
                    1.0,
                )
                teacher_triggered = False
                if args.teacher_safety_rule:
                    teacher_action, teacher_triggered = apply_collision_shield(
                        teacher_action, obs
                    )
                speed = float(env._get_vehicle().speed)
                if args.speed_governor_mps > 0:
                    teacher_action = apply_speed_governor(
                        teacher_action,
                        speed_mps=speed,
                        cap_mps=float(args.speed_governor_mps),
                    )

                observations.append(np.asarray(obs, dtype=np.float32).copy())
                teacher_actions.append(teacher_action.astype(np.float32))
                student_actions.append(student_action.astype(np.float32))
                shield_flags.append(bool(teacher_triggered))
                teacher_action_sum += teacher_action

                rollout_action = student_action
                if args.rollout_safety_rule:
                    rollout_action, _ = apply_collision_shield(
                        rollout_action, obs
                    )
                obs, _reward, terminated, truncated, info = env.step(
                    rollout_action
                )
                steps += 1
                if terminated or truncated:
                    break

            success = bool(info.get("arrive_dest", False))
            route = float(info.get("route_completion") or 0.0)
            if success:
                reason = "success"
            elif info.get("crash"):
                reason = "collision"
            elif info.get("out_of_road"):
                reason = "out_of_road"
            elif truncated:
                reason = "timeout"
            else:
                reason = "unknown"

            path = args.output_dir / f"{args.prefix}_{episode:05d}.npz"
            np.savez_compressed(
                path,
                observation=np.asarray(observations, dtype=np.float32),
                action=np.asarray(teacher_actions, dtype=np.float32),
                student_action=np.asarray(student_actions, dtype=np.float32),
                shield_triggered=np.asarray(shield_flags, dtype=bool),
                success=np.asarray(success),
                route_completion=np.asarray(route, dtype=np.float32),
                termination_reason=np.asarray(reason),
                scenario_index=np.asarray(scenario_index),
                metadrive_seed=np.asarray(args.start_seed + scenario_index),
                source=np.asarray("dagger"),
            )
            total_steps += steps
            successes += int(success)
            print(
                f"[{episode + 1}/{args.episodes}] "
                f"scenario={scenario_index} steps={steps} "
                f"student_success={success} route={route:.3f} "
                f"reason={reason} total={total_steps} "
                f"elapsed={time.time() - started:.0f}s",
                flush=True,
            )
    finally:
        env.close()

    print(
        f"Saved {args.episodes} DAgger episodes / {total_steps} steps to "
        f"{args.output_dir} ({successes}/{args.episodes} student successes) "
        f"in {time.time() - started:.1f}s"
    )


if __name__ == "__main__":
    main()

"""
DriveMind MetaDrive RGB throughput benchmark.

Run from the DriveMind project root:
    python tests/benchmark_env.py --num-envs 1 --warmup 100 --steps 500
    python tests/benchmark_env.py --num-envs 3 --warmup 100 --steps 500

This measures MetaDrive stepping + RGB capture + DriveMind observation construction.
For num_envs > 1, SubprocVecEnv runs workers in separate processes. The reported
throughput is aggregate environment steps/second. Auto-resets are included in
the timed interval, as they are in a real SB3 rollout.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from environments import DriveMindEnv


def percentile_ms(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def make_env(
    rank: int,
    seed: int,
    num_scenarios: int,
    start_scenario: int,
    map_region_size: int,
):
    """Create one independent MetaDrive environment for SubprocVecEnv."""
    def _init():
        scenario_index = (start_scenario + rank) % num_scenarios
        env = DriveMindEnv(
            {
                "num_scenarios": num_scenarios,
                "start_seed": seed,
                "map_region_size": map_region_size,
            },
            scenario_index=scenario_index,
        )
        return env

    return _init


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=100,
                        help="Vector steps excluded from timing.")
    parser.add_argument("--steps", type=int, default=500,
                        help="Timed vector steps; aggregate env steps = steps * num-envs.")
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--num-scenarios", type=int, default=20)
    parser.add_argument("--scenario-index", type=int, default=0,
                        help="First scenario index. Workers use consecutive scenario indices.")
    parser.add_argument("--map-region-size", type=int, default=1024,
                        help="MetaDrive map footprint; match TrainingConfig.map_region_size.")
    parser.add_argument("--num-envs", type=int, default=1,
                        help="Number of SubprocVecEnv workers.")
    parser.add_argument("--start-method", choices=("spawn", "forkserver", "fork"),
                        default="spawn")
    parser.add_argument("--output", type=str, default="logs/benchmark_env_baseline.json")
    args = parser.parse_args()

    if args.warmup < 0 or args.steps < 1 or args.num_envs < 1:
        parser.error("--warmup must be >= 0, --steps and --num-envs must be >= 1")
    if args.num_scenarios < 1:
        parser.error("--num-scenarios must be >= 1")
    if args.map_region_size < 1:
        parser.error("--map-region-size must be >= 1")
    if not 0 <= args.scenario_index < args.num_scenarios:
        parser.error("--scenario-index must be in [0, num-scenarios - 1]")

    env_fns = [
        make_env(
            rank,
            args.seed,
            args.num_scenarios,
            args.scenario_index,
            args.map_region_size,
        )
        for rank in range(args.num_envs)
    ]
    vec_env = SubprocVecEnv(env_fns, start_method=args.start_method)

    try:
        vec_env.seed(args.seed)
        obs = vec_env.reset()

        print("Number of workers:", args.num_envs)
        print("Scenario indices:", [
            (args.scenario_index + rank) % args.num_scenarios
            for rank in range(args.num_envs)
        ])
        print("Observation image:", obs["image"].shape, obs["image"].dtype,
              "range:", float(obs["image"].min()), float(obs["image"].max()))
        print("Observation telemetry:", obs["telemetry"].shape, obs["telemetry"].dtype)
        print(f"Warmup: {args.warmup} vector steps | Timed: {args.steps} vector steps")
        print("Actions: independently sampled random actions per worker")
        print("Note: reset time is included in SubprocVecEnv throughput.")

        # Random actions prevent a single fixed action from forcing a predictable
        # early crash pattern. Each worker receives an independently sampled action.
        for _ in range(args.warmup):
            actions = np.stack([
                vec_env.action_space.sample() for _ in range(args.num_envs)
            ])
            obs, rewards, dones, infos = vec_env.step(actions)

        vector_step_times: list[float] = []
        done_count = 0

        for _ in range(args.steps):
            actions = np.stack([
                vec_env.action_space.sample() for _ in range(args.num_envs)
            ])
            t0 = time.perf_counter()
            obs, rewards, dones, infos = vec_env.step(actions)
            vector_step_times.append(time.perf_counter() - t0)
            done_count += int(np.count_nonzero(dones))

        elapsed = sum(vector_step_times)
        aggregate_steps = args.steps * args.num_envs
        throughput = aggregate_steps / elapsed
        mean_vector_step = statistics.mean(vector_step_times)

        result = {
            "benchmark": "metadrive_rgb_subproc_throughput",
            "num_envs": args.num_envs,
            "start_method": args.start_method,
            "seed": args.seed,
            "num_scenarios": args.num_scenarios,
            "map_region_size": args.map_region_size,
            "scenario_indices": [
                (args.scenario_index + rank) % args.num_scenarios
                for rank in range(args.num_envs)
            ],
            "warmup_vector_steps": args.warmup,
            "timed_vector_steps": args.steps,
            "aggregate_env_steps": aggregate_steps,
            "elapsed_seconds": elapsed,
            "aggregate_env_steps_per_second": throughput,
            "vector_steps_per_second": args.steps / elapsed,
            "vector_step_ms_mean": mean_vector_step * 1000,
            "vector_step_ms_median": statistics.median(vector_step_times) * 1000,
            "vector_step_ms_p95": percentile_ms(vector_step_times, 95) * 1000,
            "vector_step_ms_p99": percentile_ms(vector_step_times, 99) * 1000,
            "done_count_in_timed_run": done_count,
            "done_fraction_per_worker_step": done_count / aggregate_steps,
            "image_shape_per_env": list(obs["image"].shape[1:]),
            "telemetry_shape_per_env": list(obs["telemetry"].shape[1:]),
            "reset_time_included_in_throughput": True,
        }

        print("\n===== BENCHMARK RESULT =====")
        print(json.dumps(result, indent=2))
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved: {output.resolve()}")

    finally:
        vec_env.close()


if __name__ == "__main__":
    main()

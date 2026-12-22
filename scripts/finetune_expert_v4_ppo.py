"""PPO fine-tune the v4 lidar/state student from a behaviour-cloned model.

The policy network and VecNormalize statistics start from the BC/DAgger
artifact.  PPO then optimizes the driving reward while validation evaluation
after each chunk selects the best checkpoint.  The final test seed range is
never used for model selection.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import VecNormalize

from training.config import TrainingConfig
from training.expert_imitation import save_json, v4_training_config
from training.train import _run_heldout_evaluation
from training_env import create_training_venv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc-model", type=Path, required=True)
    parser.add_argument("--bc-vecnormalize", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/expert_v4_ppo_ft"),
    )
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--chunk-timesteps", type=int, default=25_000)
    parser.add_argument("--num-envs", type=int, default=3)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-start-seed", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--log-std", type=float, default=-1.5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--test-episodes", type=int, default=None)
    parser.add_argument("--skip-final-test", action="store_true")
    return parser.parse_args()


def _training_vec_env(config: TrainingConfig, vecnormalize_path: Path) -> VecNormalize:
    raw = create_training_venv(config)
    env = VecNormalize.load(str(vecnormalize_path), raw)
    env.training = True
    env.norm_obs = True
    env.norm_reward = bool(config.normalize_rewards)
    env.clip_obs = float(config.clip_obs)
    return env


def _score(summary: dict) -> tuple[float, float, float]:
    metrics = summary["metrics"]
    return (
        float(metrics.get("success_rate") or 0.0),
        float(metrics.get("route_completion", {}).get("mean") or 0.0),
        float(metrics.get("episode_reward", {}).get("mean") or 0.0),
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    experiment_name = args.experiment_name or args.output_dir.name
    config_kwargs = {}
    if args.test_episodes is not None:
        config_kwargs["test_episodes"] = int(args.test_episodes)
    config = v4_training_config(
        experiment_name=experiment_name,
        num_envs=args.num_envs,
        total_timesteps=args.total_timesteps,
        n_eval_episodes=args.eval_episodes,
        eval_start_seed=args.eval_start_seed,
        eval_frequency=args.chunk_timesteps,
        checkpoint_frequency=args.chunk_timesteps,
        **config_kwargs,
    )
    config.create_directories()
    config.save_json(args.output_dir / "run_config.json")
    config.save_json(config.checkpoint_dir / "run_config.json")
    config.save_json(config.log_dir / "run_config.json")

    latest_model = args.output_dir / "latest_model.zip"
    latest_vec = args.output_dir / "latest_vecnormalize.pkl"
    best_dir = args.output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_model = best_dir / "best_model.zip"
    best_vec = best_dir / "best_vecnormalize.pkl"

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = _training_vec_env(config, args.bc_vecnormalize)
    policy_kwargs = {
        "activation_fn": torch.nn.Tanh,
        "net_arch": {
            "pi": list(args.hidden_sizes),
            "vf": list(args.hidden_sizes),
        },
    }
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=FloatSchedule(args.clip_range),
        ent_coef=args.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        target_kl=0.03,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(args.output_dir / "tensorboard"),
        seed=args.seed,
        device=args.device,
        verbose=0,
    )
    bc_model = PPO.load(str(args.bc_model), device=args.device)
    model.policy.load_state_dict(bc_model.policy.state_dict())
    with torch.no_grad():
        model.policy.log_std.data.fill_(float(args.log_std))

    # Publish a baseline artifact before any PPO update.
    model.save(str(latest_model))
    env.save(str(latest_vec))

    best_score = None
    summaries: list[dict] = []

    # Evaluate the initial BC policy as the first candidate.
    env.close()
    env = None
    baseline_summary = _run_heldout_evaluation(
        config,
        model_path=latest_model,
        vecnormalize_path=latest_vec,
        output_dir=args.output_dir / "eval" / "step_0",
        config_path=args.output_dir / "run_config.json",
    )
    score = _score(baseline_summary)
    best_score = score
    shutil.copy2(latest_model, best_model)
    shutil.copy2(latest_vec, best_vec)
    save_json(best_dir / "best_eval_summary.json", baseline_summary)
    summaries.append(baseline_summary)
    print(
        f"[eval step 0] success={score[0]:.1%} route={score[1]:.1%} "
        f"reward={score[2]:.2f}",
        flush=True,
    )

    env = _training_vec_env(config, latest_vec)
    model.set_env(env)

    target = model.num_timesteps + args.total_timesteps
    while model.num_timesteps < target:
        chunk = min(args.chunk_timesteps, target - model.num_timesteps)
        print(
            f"\nPPO chunk: {chunk} steps "
            f"({model.num_timesteps} -> {model.num_timesteps + chunk})",
            flush=True,
        )
        model.learn(
            total_timesteps=chunk,
            callback=CheckpointCallback(
                save_freq=max(chunk // args.num_envs, 1),
                save_path=str(args.output_dir / "checkpoints"),
                name_prefix="ppo_v4",
                save_vecnormalize=True,
                verbose=0,
            ),
            reset_num_timesteps=False,
        )
        model.save(str(latest_model))
        env.save(str(latest_vec))

        env.close()
        env = None
        step_summary = _run_heldout_evaluation(
            config,
            model_path=latest_model,
            vecnormalize_path=latest_vec,
            output_dir=args.output_dir / "eval" / f"step_{model.num_timesteps}",
            config_path=args.output_dir / "run_config.json",
        )
        summaries.append(step_summary)
        score = _score(step_summary)
        print(
            f"[eval step {model.num_timesteps}] "
            f"success={score[0]:.1%} route={score[1]:.1%} "
            f"reward={score[2]:.2f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            shutil.copy2(latest_model, best_model)
            shutil.copy2(latest_vec, best_vec)
            save_json(best_dir / "best_eval_summary.json", step_summary)
            print("New best validation checkpoint saved.", flush=True)

        if model.num_timesteps >= target:
            break
        env = _training_vec_env(config, latest_vec)
        model.set_env(env)

    if env is not None:
        env.close()
    shutil.copy2(best_model, args.output_dir / "final_model.zip")
    shutil.copy2(best_vec, args.output_dir / "final_vecnormalize.pkl")

    # Final held-out test uses seeds disjoint from training/validation.
    if not args.skip_final_test:
        test_summary = _run_heldout_evaluation(
            config,
            model_path=args.output_dir / "final_model.zip",
            vecnormalize_path=args.output_dir / "final_vecnormalize.pkl",
            output_dir=args.output_dir / "final_test",
            config_path=args.output_dir / "run_config.json",
            start_seed=config.test_start_seed,
            episodes=config.test_episodes,
        )
    else:
        test_summary = None
    summary = {
        "method": "behaviour_cloning_dagger_plus_ppo_finetune",
        "bc_model": str(args.bc_model),
        "bc_vecnormalize": str(args.bc_vecnormalize),
        "best_validation_score": list(best_score),
        "chunk_evaluations": summaries,
        "final_test": test_summary,
    }
    save_json(args.output_dir / "finetune_summary.json", summary)
    if test_summary is not None:
        print("Final test metrics:", json.dumps(test_summary["metrics"], indent=2))
    else:
        print("Skipped final test.")


if __name__ == "__main__":
    main()

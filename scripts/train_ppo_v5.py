"""Pure-RL PPO training for the v5 camera + sensor MetaDrive environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from training.config import TrainingConfig
from training.train import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument(
        "--vae",
        type=Path,
        default=Path("checkpoints/vae_metadrive/vae.pt"),
    )
    parser.add_argument("--experiment-name", default="ppo_v5_camera_vae_rl")
    parser.add_argument("--num-envs", type=int, default=3)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--eval-frequency", type=int, default=100_000)
    parser.add_argument("--checkpoint-frequency", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-start-seed", type=int, default=100_000)
    parser.add_argument("--test-start-seed", type=int, default=200_000)
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-final-test", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainingConfig:
    if not args.vae.is_file():
        raise FileNotFoundError(
            f"VAE checkpoint not found: {args.vae}. Run scripts/train_camera_vae.py first."
        )
    return TrainingConfig(
        experiment_name=args.experiment_name,
        seed=args.seed,
        observation_version="v5",
        reward_version="v3",
        vae_checkpoint=args.vae,
        num_envs=args.num_envs,
        start_seed=4101,
        num_scenarios=10_000,
        store_map=False,
        map_region_size=1024,
        horizon=args.horizon,
        reward_v3_target_speed_kmh=25.0,
        reward_v3_min_speed_kmh=20.0,
        reward_v3_max_speed_kmh=35.0,
        policy_network=[400, 300],
        value_network=[400, 300],
        features_dim=256,
        total_timesteps=args.timesteps,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        normalize_observations=True,
        normalize_rewards=False,
        clip_obs=10.0,
        checkpoint_frequency=args.checkpoint_frequency,
        eval_enabled=not args.no_eval,
        eval_frequency=args.eval_frequency,
        n_eval_episodes=args.eval_episodes,
        eval_start_seed=args.eval_start_seed,
        eval_map_region_size=1024,
        eval_deterministic=True,
        test_start_seed=args.test_start_seed,
        test_episodes=args.test_episodes,
        final_test_enabled=not args.no_final_test,
        export_bundle=True,
    )


if __name__ == "__main__":
    train(build_config(parse_args()))

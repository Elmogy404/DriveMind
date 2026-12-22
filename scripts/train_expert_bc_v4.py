"""Train a v4 lidar/state student by behaviour cloning + DAgger data.

The student is an SB3 ``PPO`` ``MlpPolicy`` (two tanh hidden layers), trained
with supervised MSE on the policy mean to reproduce MetaDrive's privileged
275-d expert actions.  It is a genuinely learned policy, not a hand-coded
controller or the expert network itself.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from training.expert_imitation import (
    build_v4_ppo,
    eval_mse,
    fit_observation_stats,
    load_demonstrations,
    normalize_obs,
    predict_mean_actions,
    save_box_vecnormalize,
    save_json,
    train_bc_epochs,
    v4_training_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dirs",
        type=Path,
        nargs="+",
        default=[Path("datasets/expert_v4")],
        help="One or more directories containing demonstration .npz files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/ppo_expert_v4_bc"),
    )
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--include-failures", action="store_true")
    parser.add_argument(
        "--apply-shield-teacher",
        action="store_true",
        help=(
            "Relabel stored demonstrations with the hand-coded collision shield "
            "and upweight rare braking samples. The resulting student is still "
            "a plain learned network evaluated without the shield."
        ),
    )
    parser.add_argument("--triggered-weight", type=float, default=5.0)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--init-model",
        type=Path,
        default=None,
        help="Optional existing v4 model to continue supervised training.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )

    data = load_demonstrations(
        args.data_dirs,
        include_failures=args.include_failures,
        apply_shield_teacher=args.apply_shield_teacher,
        triggered_weight=args.triggered_weight,
    )
    total = len(data.actions)
    shield_triggers = int(sum(item.get("shield_triggered", 0) for item in data.metadata))
    print(
        f"Loaded {len(data.metadata)} episodes / {total} transitions "
        f"from {[str(path) for path in args.data_dirs]} "
        f"(shield_triggers={shield_triggers}, "
        f"shield_teacher={args.apply_shield_teacher})",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    permutation = rng.permutation(total)
    if 0.0 < args.val_fraction < 1.0 and total >= 100:
        val_count = max(1, int(round(total * args.val_fraction)))
        val_idx = permutation[:val_count]
        train_idx = permutation[val_count:]
    else:
        val_idx = np.zeros(0, dtype=np.int64)
        train_idx = permutation

    train_obs = data.observations[train_idx]
    train_act = data.actions[train_idx]
    train_weights = data.weights[train_idx]
    mean, var, count = fit_observation_stats(train_obs)
    train_obs_n = normalize_obs(train_obs, mean, var)
    val_obs_n = normalize_obs(data.observations[val_idx], mean, var)
    val_act = data.actions[val_idx]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.init_model is not None:
        from stable_baselines3 import PPO

        model = PPO.load(str(args.init_model), device=device)
        print("Initialized supervised training from", args.init_model)
    else:
        model = build_v4_ppo(
            seed=args.seed,
            hidden_sizes=args.hidden_sizes,
            device=device,
        )

    vecnormalize_path = save_box_vecnormalize(
        args.output_dir / "vecnormalize.pkl",
        mean,
        var,
        count,
    )
    latest_path = args.output_dir / "bc_model_latest.zip"

    started = time.time()
    train_losses = train_bc_epochs(
        model,
        train_obs_n,
        train_act,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=device,
        seed=args.seed,
        sample_weights=train_weights if args.apply_shield_teacher else None,
        save_latest=lambda _epoch, _loss: model.save(str(latest_path)),
    )

    train_pred = predict_mean_actions(model, train_obs_n, device=device)
    train_mse = float(np.mean((train_pred - train_act) ** 2))
    train_mae = float(np.mean(np.abs(train_pred - train_act)))
    val_mse = eval_mse(model, val_obs_n, val_act, device=device) if len(val_idx) else None
    val_mae = (
        float(
            np.mean(
                np.abs(
                    predict_mean_actions(model, val_obs_n, device=device)
                    - val_act
                )
            )
        )
        if len(val_idx)
        else None
    )

    model_path = args.output_dir / "bc_model.zip"
    model.save(str(model_path))

    experiment_name = (
        args.experiment_name
        if args.experiment_name
        else args.output_dir.name
    )
    config = v4_training_config(
        experiment_name=experiment_name,
    )
    config.save_json(args.output_dir / "run_config.json")

    summary = {
        "method": "supervised_imitation_bc_dagger",
        "observation_version": "v4",
        "observation_dim": int(data.observations.shape[1]),
        "data_dirs": [str(path) for path in args.data_dirs],
        "episodes": len(data.metadata),
        "transitions": int(total),
        "train_transitions": int(len(train_idx)),
        "validation_transitions": int(len(val_idx)),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "hidden_sizes": list(args.hidden_sizes),
        "include_failures": bool(args.include_failures),
        "apply_shield_teacher": bool(args.apply_shield_teacher),
        "shield_triggers": shield_triggers,
        "triggered_weight": float(args.triggered_weight),
        "seed": int(args.seed),
        "device": device,
        "train_mse": train_mse,
        "train_mae": train_mae,
        "validation_mse": val_mse,
        "validation_mae": val_mae,
        "epoch_train_mse": train_losses,
        "wall_time_s": time.time() - started,
        "model": str(model_path),
        "vecnormalize": str(vecnormalize_path),
        "config": str(args.output_dir / "run_config.json"),
    }
    save_json(args.output_dir / "bc_summary.json", summary)
    print(
        f"Done: train_mse={train_mse:.8f} train_mae={train_mae:.6f} "
        f"val_mse={val_mse} val_mae={val_mae} "
        f"wall={summary['wall_time_s']:.1f}s",
        flush=True,
    )
    print("Saved", model_path, vecnormalize_path)


if __name__ == "__main__":
    main()

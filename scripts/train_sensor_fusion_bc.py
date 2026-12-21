"""Behaviour-clone a v3 sensor-fusion policy from expert demonstrations.

The camera/lidar fusion network is initialised from the best v2 camera
checkpoint, then the policy mean is trained with supervised MSE to predict the
speed-governed lidar-expert actions.  The resulting model can be evaluated
directly or used as the initialisation for PPO fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stable_baselines3 import PPO

from training.config import TrainingConfig
from training.warm_start import warm_start_sensor_fusion
from training_env import create_training_env
from vision.feature_extractor_v3 import DriveMindSensorFusionFeatureExtractor

V2_EXPERIMENT = Path(
    "checkpoints/ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation"
)
V2_CHECKPOINT = (
    V2_EXPERIMENT
    / "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_149994_steps.zip"
)
V2_VECNORMALIZE = (
    V2_EXPERIMENT
    / "ppo_vision_telemetry_uint8_3env_1024_rewardv2_navigation_vecnormalize_149994_steps.pkl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demos-dir",
        type=Path,
        default=Path("datasets/sensor_fusion_expert"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/ppo_sensor_fusion_bc"),
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--include-failures", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def load_demonstrations(
    directory: Path,
    include_failures: bool,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    files = sorted(directory.glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"No episode_*.npz files in {directory}")

    episodes = []
    metadata = []
    for path in files:
        with np.load(path, allow_pickle=True) as data:
            success = bool(data["success"]) if "success" in data else True
            if not include_failures and not success:
                continue
            episodes.append(
                {
                    "image": data["image"],
                    "telemetry": data["telemetry"],
                    "navigation": data["navigation"],
                    "lidar": data["lidar"],
                    "action": data["action"],
                }
            )
            metadata.append(
                {
                    "file": path.name,
                    "success": success,
                    "route_completion": (
                        float(data["route_completion"])
                        if "route_completion" in data
                        else None
                    ),
                    "termination_reason": (
                        str(data["termination_reason"])
                        if "termination_reason" in data
                        else None
                    ),
                    "steps": int(len(data["action"])),
                }
            )

    if not episodes:
        raise RuntimeError(
            "No demonstrations left after filtering. "
            "Try --include-failures or collect more episodes."
        )

    arrays = {
        key: np.concatenate([episode[key] for episode in episodes], axis=0)
        for key in ("image", "telemetry", "navigation", "lidar", "action")
    }
    return arrays, metadata


def load_telemetry_normalizer() -> tuple[np.ndarray, np.ndarray]:
    with open(V2_VECNORMALIZE, "rb") as handle:
        vec = pickle.load(handle)
    stats = vec.obs_rms["telemetry"]
    mean = np.asarray(stats.mean, dtype=np.float32)
    var = np.asarray(stats.var, dtype=np.float32)
    return mean, var


def build_model() -> tuple[PPO, object]:
    config = TrainingConfig(
        experiment_name="ppo_sensor_fusion_bc",
        observation_version="v3",
        reward_version="v2",
        num_envs=1,
        start_seed=4101,
        num_scenarios=1,
        horizon=2,
        map_region_size=1024,
        lidar_num_lasers=60,
        lidar_distance_m=50.0,
        total_timesteps=1,
        eval_enabled=False,
        export_bundle=False,
    )
    env = create_training_env(config)
    mean, var = load_telemetry_normalizer()
    env.obs_rms["telemetry"].mean = mean.copy()
    env.obs_rms["telemetry"].var = var.copy()
    env.obs_rms["telemetry"].count = 1.0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy_kwargs = {
        "features_extractor_class": DriveMindSensorFusionFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": config.features_dim},
        "net_arch": {
            "pi": config.policy_network,
            "vf": config.value_network,
        },
    }
    model = PPO(
        policy="MultiInputPolicy",
        env=env,
        learning_rate=config.learning_rate,
        n_steps=32,
        batch_size=32,
        n_epochs=1,
        policy_kwargs=policy_kwargs,
        seed=config.seed,
        device=device,
        verbose=0,
    )
    report = warm_start_sensor_fusion(model, V2_CHECKPOINT)
    print("Warm start:", report, "device:", device)
    return model, env


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    demonstrations, metadata = load_demonstrations(
        args.demos_dir,
        include_failures=args.include_failures,
    )
    total = len(demonstrations["action"])
    successes = sum(int(item["success"]) for item in metadata)
    print(
        f"Loaded {len(metadata)} episodes / {total} steps "
        f"({successes} successful episodes)"
    )

    mean, var = load_telemetry_normalizer()
    telemetry = (
        demonstrations["telemetry"] - mean
    ) / np.sqrt(var + 1e-8)
    telemetry = np.clip(telemetry, -10.0, 10.0).astype(np.float32)

    model, env = build_model()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vecnormalize_path = args.output_dir / "bc_vecnormalize.pkl"
    env.save(str(vecnormalize_path))
    env.close()

    policy = model.policy
    policy.train()
    device = next(policy.parameters()).device
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)

    tensors = {
        "image": torch.from_numpy(demonstrations["image"]),
        "telemetry": torch.from_numpy(telemetry),
        "navigation": torch.from_numpy(demonstrations["navigation"]),
        "lidar": torch.from_numpy(demonstrations["lidar"]),
        "action": torch.from_numpy(demonstrations["action"]),
    }

    final_loss = float("nan")
    model_path = args.output_dir / "bc_model.zip"
    try:
        for epoch in range(1, args.epochs + 1):
            permutation = np.random.permutation(total)
            losses = []
            for start in range(0, total, args.batch_size):
                indices = permutation[start : start + args.batch_size]
                index = torch.from_numpy(indices)
                # The feature extractors expect images already scaled to
                # [0, 1] (SB3 preprocess_obs does this during PPO).  Direct
                # behaviour-cloning calls must perform the /255 conversion on
                # each batch; converting the whole dataset would use multiple
                # gigabytes of RAM.
                image = tensors["image"][index].to(
                    device=device, dtype=torch.float32
                ).div_(255.0)
                observations = {
                    "image": image,
                    "telemetry": tensors["telemetry"][index].to(device),
                    "navigation": tensors["navigation"][index].to(device),
                    "lidar": tensors["lidar"][index].to(device),
                }
                target = tensors["action"][index].to(device)
                features = policy.extract_features(observations)
                latent_pi = policy.mlp_extractor.forward_actor(features)
                predicted = policy.action_net(latent_pi)
                loss = F.mse_loss(predicted, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            final_loss = float(np.mean(losses))
            print(
                f"epoch {epoch}/{args.epochs} "
                f"mse={final_loss:.6f} "
                f"batch_mse={np.mean(losses):.6f}",
                flush=True,
            )
            model.save(str(args.output_dir / "bc_model_latest.zip"))
    finally:
        # Always publish the final model and summary, even if training is
        # interrupted after one or more epochs.
        model.save(str(model_path))
        summary = {
            "episodes": len(metadata),
            "steps": total,
            "successful_episodes": successes,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "final_mse": final_loss,
            "model": str(model_path),
            "vecnormalize": str(vecnormalize_path),
            "demonstrations": metadata,
        }
        with open(args.output_dir / "bc_summary.json", "w") as handle:
            json.dump(summary, handle, indent=2)
        print(f"Saved {model_path} and {vecnormalize_path}")
        print(f"Summary: {args.output_dir / 'bc_summary.json'}")


if __name__ == "__main__":
    main()

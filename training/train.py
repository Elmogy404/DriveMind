import json
import math
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import VecNormalize

from training.checkpoint import export_bundle
from training.config import TrainingConfig
from training.warm_start import warm_start_sensor_fusion
from training_env import create_training_env, create_training_venv
from environments.navigation_planner import NAV_PLANNER_DIM
from environments.obstacle_observation import OBSTACLE_FEATURE_DIM
from environments.lead_vehicle_observation import LEAD_VEHICLE_DIM
from vision.feature_extractor import DriveMindFeatureExtractor
from vision.feature_extractor_v2 import DriveMindNavigationFeatureExtractor
from vision.feature_extractor_v3 import DriveMindSensorFusionFeatureExtractor
from vision.feature_extractor_v5 import DriveMindCameraVAEFeatureExtractor


def _load_normalized_env(
    config: TrainingConfig,
    vecnormalize_path: Path,
) -> VecNormalize:
    """Create fresh MetaDrive workers and restore saved normalization stats."""
    raw_env = create_training_venv(config)
    env = VecNormalize.load(str(vecnormalize_path), raw_env)
    env.training = True
    return env


def _load_best_eval_summary(summary_path: Path) -> Optional[dict]:
    """Load a previous best-evaluation summary, if it is usable."""
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = summary["metrics"]
        success_rate = float(metrics.get("success_rate") or 0.0)
        route_completion = float(
            metrics.get("route_completion", {}).get("mean") or 0.0
        )
        mean_reward = float(metrics["episode_reward"]["mean"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if not all(
        math.isfinite(value)
        for value in (success_rate, route_completion, mean_reward)
    ):
        return None
    return summary


def _run_heldout_evaluation(
    config: TrainingConfig,
    model_path: Path,
    vecnormalize_path: Path,
    output_dir: Path,
    *,
    config_path: Optional[Path] = None,
    start_seed: Optional[int] = None,
    episodes: Optional[int] = None,
) -> dict:
    """Evaluate with the training renderers stopped.

    MetaDrive/Panda3D deadlocks on WSL2 if a held-out environment is created
    while the training workers are still alive.  Running the existing offline
    evaluator in a fresh process, after closing the training env, is reliable
    and also keeps peak memory to four MetaDrive instances at most.
    """
    project_root = Path(__file__).resolve().parent.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation_start_seed = (
        config.eval_start_seed if start_seed is None else int(start_seed)
    )
    evaluation_episodes = (
        config.n_eval_episodes if episodes is None else int(episodes)
    )
    if config_path is None:
        config_path = config.checkpoint_dir / "run_config.json"

    command = [
        sys.executable,
        "-m",
        "evaluation.evaluate_ppo",
        "--model",
        str(model_path),
        "--vecnormalize",
        str(vecnormalize_path),
        "--config-json",
        str(config_path),
        "--episodes",
        str(evaluation_episodes),
        "--start-seed",
        str(evaluation_start_seed),
        "--train-start-seed",
        str(config.start_seed),
        "--train-num-scenarios",
        str(config.num_scenarios),
        "--horizon",
        str(config.horizon),
        "--observation-version",
        config.observation_version,
        "--reward-version",
        config.reward_version,
        "--output-dir",
        str(output_dir),
        # Use CUDA for policy/VAE inference in the evaluation worker when
        # available; the MetaDrive camera/worker process stays CPU-side.
        "--device",
        "cuda" if torch.cuda.is_available() else "cpu",
    ]
    if config.eval_speed_governor_mps is not None:
        command.extend(
            ["--speed-governor-mps", str(config.eval_speed_governor_mps)]
        )
    if not config.eval_deterministic:
        command.append("--stochastic")

    process_env = os.environ.copy()
    # Include the project and its bundled MetaDrive package explicitly. This
    # also makes the evaluator work from a native WSL copy without an editable
    # install, while remaining harmless in the main checkout.
    pythonpath = [
        str(project_root),
        str(project_root / "metadrive"),
    ]
    existing_pythonpath = process_env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath.append(existing_pythonpath)
    process_env["PYTHONPATH"] = os.pathsep.join(pythonpath)

    print("\nRunning held-out evaluation...")
    print(" ".join(command))
    subprocess.run(
        command,
        check=True,
        cwd=str(project_root),
        env=process_env,
    )

    summary_path = output_dir / "evaluation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    return json.loads(summary_path.read_text(encoding="utf-8"))


def train(config: Optional[TrainingConfig] = None):
    if config is None:
        config = TrainingConfig()

    if (
        config.observation_version != "v1"
        or config.reward_version != "legacy"
    ) and config.experiment_name == TrainingConfig().experiment_name:
        raise ValueError(
            "Opt-in observation/reward versions require a distinct "
            "experiment_name so an existing run is never overwritten."
        )

    cuda_available = torch.cuda.is_available()
    device = "cuda" if cuda_available else "cpu"

    print("=" * 50)
    print("DriveMind PPO Training")
    print("=" * 50)

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_properties = torch.cuda.get_device_properties(0)
        total_vram = gpu_properties.total_memory / (1024 ** 3)

        print(f"\nGPU: {gpu_name}")
        print(f"Total VRAM: {total_vram:.2f} GB")
        print(f"PyTorch CUDA: {torch.version.cuda}")
    else:
        print(
            "\nCUDA is not available. Falling back to CPU training; "
            "the environment workers remain unchanged."
        )

    config.create_directories()

    config_path = config.save_json()
    # Keep a second copy next to TensorBoard logs for convenience.
    config.log_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(config.log_dir / "run_config.json")
    print("Effective config snapshot:", config_path)

    final_model_path = config.checkpoint_dir / "final_model.zip"
    final_normalization_path = (
        config.checkpoint_dir / "final_vecnormalize.pkl"
    )
    latest_model_path = config.checkpoint_dir / "latest_model.zip"
    latest_normalization_path = (
        config.checkpoint_dir / "latest_vecnormalize.pkl"
    )
    best_dir = config.checkpoint_dir / "best"
    best_model_path = best_dir / "best_model.zip"
    best_normalization_path = best_dir / "best_vecnormalize.pkl"
    best_dir.mkdir(parents=True, exist_ok=True)

    env = None
    # Checkpoints are selected for held-out success first, then route
    # completion, then reward. This keeps the best artifact aligned with the
    # actual goal instead of preferring a high-reward policy that never
    # reaches the destination.
    best_score = None
    best_success_rate = None
    best_route_completion = None
    best_mean_reward = float("-inf")

    # A resumed run (or a run started from an existing best checkpoint) must
    # inherit the previous best score. Otherwise its first, possibly worse,
    # evaluation would overwrite a better checkpoint that was copied in.
    previous_best_summary = None
    if (
        best_model_path.exists()
        and best_normalization_path.exists()
        and (best_dir / "best_eval_summary.json").exists()
    ):
        previous_best_summary = _load_best_eval_summary(
            best_dir / "best_eval_summary.json"
        )
        if previous_best_summary is not None:
            previous_metrics = previous_best_summary["metrics"]
            best_success_rate = float(
                previous_metrics.get("success_rate") or 0.0
            )
            best_route_completion = float(
                previous_metrics.get("route_completion", {}).get("mean") or 0.0
            )
            best_mean_reward = float(
                previous_metrics["episode_reward"]["mean"]
            )
            best_score = (
                best_success_rate,
                best_route_completion,
                best_mean_reward,
            )
            print(
                "Loaded previous best score: "
                f"success={best_success_rate:.1%}, "
                f"route={best_route_completion:.1%}, "
                f"reward={best_mean_reward:.2f}"
            )
        else:
            print(
                "Warning: ignored an unreadable previous best summary at "
                f"{best_dir / 'best_eval_summary.json'}"
            )

    try:
        print("\nInitializing environment...")

        if config.resume_training:
            print("\nResume Training Mode")

            if not final_model_path.exists():
                raise FileNotFoundError(final_model_path)

            if not final_normalization_path.exists():
                raise FileNotFoundError(final_normalization_path)

            env = _load_normalized_env(config, final_normalization_path)

            # Restore PPO weights and optimizer state.
            model = PPO.load(
                str(final_model_path),
                env=env,
                device=device,
            )

            # PPO.load restores the hyperparameters that were saved with the
            # checkpoint, silently ignoring changed TrainingConfig values. Apply
            # the scheduler-independent settings explicitly for resumed runs.
            # Do not change n_steps or batch_size here: the rollout buffer was
            # built with the saved values before this point.
            model.learning_rate = config.learning_rate
            model._setup_lr_schedule()
            model.n_epochs = config.n_epochs
            model.ent_coef = config.ent_coef
            model.clip_range = FloatSchedule(config.clip_range)
            model.gamma = config.gamma
            model.gae_lambda = config.gae_lambda
            model.vf_coef = config.vf_coef
            model.max_grad_norm = config.max_grad_norm

            print("Previous checkpoint loaded.")
            print("Previous timesteps:", model.num_timesteps)
            print(
                "Applied resumed hyperparameters: "
                f"learning_rate={model.learning_rate}, "
                f"n_epochs={model.n_epochs}, "
                f"ent_coef={model.ent_coef}, "
                f"clip_range={config.clip_range}"
            )

        else:
            print("\nNew Training Mode")

            env = create_training_env(config)
            if config.warm_start_vecnormalize_from is not None:
                # VecNormalize.load() rejects a v3 observation space because
                # its key set differs from v2.  The telemetry statistics are
                # still compatible, so copy only that RunningMeanStd.
                with open(config.warm_start_vecnormalize_from, "rb") as handle:
                    source_stats = pickle.load(handle)
                if "telemetry" not in getattr(source_stats, "obs_rms", {}):
                    raise ValueError(
                        "VecNormalize source has no telemetry statistics: "
                        f"{config.warm_start_vecnormalize_from}"
                    )
                env.obs_rms["telemetry"] = source_stats.obs_rms["telemetry"]
                print(
                    "Warm-started telemetry normalization from:",
                    config.warm_start_vecnormalize_from,
                )

            if config.observation_version in ("v5", "v6", "v7", "v8"):
                if config.vae_checkpoint is None:
                    raise ValueError(
                        f"observation_version {config.observation_version!r} "
                        "requires config.vae_checkpoint"
                    )
                policy = "MultiInputPolicy"
                feature_extractor_kwargs = {
                    "features_dim": config.features_dim,
                    "vae_checkpoint": str(config.vae_checkpoint),
                }
                if config.observation_version in ("v6", "v7", "v8"):
                    feature_extractor_kwargs["planner_dim"] = NAV_PLANNER_DIM
                if config.observation_version in ("v7", "v8"):
                    feature_extractor_kwargs["lidar_dim"] = int(
                        config.lidar_num_lasers
                    )
                    feature_extractor_kwargs["obstacle_dim"] = OBSTACLE_FEATURE_DIM
                if config.observation_version == "v8":
                    feature_extractor_kwargs["lead_dim"] = LEAD_VEHICLE_DIM
                policy_kwargs = {
                    "features_extractor_class": DriveMindCameraVAEFeatureExtractor,
                    "features_extractor_kwargs": feature_extractor_kwargs,
                    "net_arch": {
                        "pi": config.policy_network,
                        "vf": config.value_network,
                    },
                    "log_std_init": config.log_std_init,
                    "use_expln": config.use_expln,
                    "squash_output": config.squash_output,
                }
            elif config.observation_version == "v4":
                policy = "MlpPolicy"
                policy_kwargs = {
                    "activation_fn": torch.nn.Tanh,
                    "net_arch": {
                        "pi": config.policy_network,
                        "vf": config.value_network,
                    },
                    "log_std_init": config.log_std_init,
                    "use_expln": config.use_expln,
                    "squash_output": config.squash_output,
                }
            else:
                if config.observation_version == "v3":
                    features_extractor_class = DriveMindSensorFusionFeatureExtractor
                elif config.observation_version == "v2":
                    features_extractor_class = DriveMindNavigationFeatureExtractor
                elif config.observation_version == "v1":
                    features_extractor_class = DriveMindFeatureExtractor
                else:
                    raise ValueError(
                        "observation_version must be 'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7' or 'v8', got "
                        f"{config.observation_version!r}"
                    )

                policy = "MultiInputPolicy"
                policy_kwargs = {
                    "features_extractor_class": features_extractor_class,
                    "features_extractor_kwargs": {
                        "features_dim": config.features_dim,
                    },
                    "net_arch": {
                        "pi": config.policy_network,
                        "vf": config.value_network,
                    },
                    "log_std_init": config.log_std_init,
                    "use_expln": config.use_expln,
                    "squash_output": config.squash_output,
                }

            model = PPO(
                policy=policy,
                env=env,

                learning_rate=config.learning_rate,
                n_steps=config.n_steps,
                batch_size=config.batch_size,
                n_epochs=config.n_epochs,

                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                clip_range=config.clip_range,
                ent_coef=config.ent_coef,
                vf_coef=config.vf_coef,
                max_grad_norm=config.max_grad_norm,
                use_sde=config.use_sde,
                sde_sample_freq=config.sde_sample_freq,
                target_kl=config.target_kl,

                policy_kwargs=policy_kwargs,

                tensorboard_log=str(config.tensorboard_dir),

                seed=config.seed,
                device=device,
                verbose=1,
            )

        if config.warm_start_from is not None:
            if config.observation_version != "v3":
                raise ValueError(
                    "warm_start_from is only supported for observation_version 'v3'"
                )
            report = warm_start_sensor_fusion(model, config.warm_start_from)
            print(
                "Warm-started v3 from:",
                config.warm_start_from,
                f"(copied={report['copied']}, skipped={report['skipped']})",
            )

        print("\nPPO initialized.")
        print("Model device:", model.device)

        if cuda_available and model.device.type != "cuda":
            raise RuntimeError(
                f"Expected CUDA, got {model.device}"
            )

        checkpoint_callback = CheckpointCallback(
            save_freq=max(
                config.checkpoint_frequency // config.num_envs,
                1
            ),
            save_path=str(config.checkpoint_dir),
            name_prefix=config.experiment_name,
            save_vecnormalize=True,
            verbose=1,
        )

        print("\nStarting training...")
        print("Additional timesteps:", config.total_timesteps)
        print(
            "Checkpoint frequency:", config.checkpoint_frequency,
            "env steps"
        )
        if config.eval_enabled:
            print(
                "Evaluation frequency:", config.eval_frequency,
                "env steps | held-out seed start:", config.eval_start_seed,
                "| episodes:", config.n_eval_episodes,
            )

        target_timesteps = model.num_timesteps + config.total_timesteps
        if config.eval_enabled and config.eval_frequency > 0:
            chunk_timesteps = config.eval_frequency
        else:
            chunk_timesteps = max(config.total_timesteps, 1)

        first_chunk = True

        while model.num_timesteps < target_timesteps:
            remaining = target_timesteps - model.num_timesteps
            this_chunk = min(chunk_timesteps, remaining)

            print(
                f"\nTraining chunk: {this_chunk} steps "
                f"(timestep {model.num_timesteps} -> "
                f"{model.num_timesteps + this_chunk})"
            )

            model.learn(
                total_timesteps=this_chunk,
                callback=CallbackList([checkpoint_callback]),
                tb_log_name=config.experiment_name,
                reset_num_timesteps=(
                    first_chunk and not config.resume_training
                ),
            )
            first_chunk = False

            model.save(str(latest_model_path))
            env.save(str(latest_normalization_path))

            if not config.eval_enabled:
                if model.num_timesteps >= target_timesteps:
                    break
                continue

            # Stop every training renderer before starting evaluation.
            print("\nClosing training environment before evaluation...")
            env.close()
            env = None

            evaluation_dir = (
                config.log_dir
                / "eval"
                / f"step_{model.num_timesteps}"
            )
            summary = _run_heldout_evaluation(
                config,
                model_path=latest_model_path,
                vecnormalize_path=latest_normalization_path,
                output_dir=evaluation_dir,
                config_path=config_path,
            )

            metrics = summary["metrics"]
            mean_reward = float(metrics["episode_reward"]["mean"])
            mean_length = float(metrics["episode_length"]["mean"])
            success_rate = float(metrics.get("success_rate") or 0.0)
            route_completion = float(
                metrics.get("route_completion", {}).get("mean") or 0.0
            )
            score = (success_rate, route_completion, mean_reward)

            print(
                f"Eval reward: {mean_reward:.2f} | "
                f"episode length: {mean_length:.1f} | "
                f"success rate: {success_rate:.1%} | "
                f"route completion: {route_completion:.1%}"
            )

            model.logger.record("eval/mean_reward", mean_reward)
            model.logger.record("eval/mean_ep_length", mean_length)
            model.logger.record("eval/success_rate", success_rate)
            model.logger.record("eval/route_completion", route_completion)
            model.logger.record("eval/timesteps", model.num_timesteps)
            model.logger.dump(model.num_timesteps)

            if best_score is None or score > best_score:
                best_score = score
                best_success_rate = success_rate
                best_route_completion = route_completion
                best_mean_reward = mean_reward
                shutil.copy2(latest_model_path, best_model_path)
                shutil.copy2(
                    latest_normalization_path,
                    best_normalization_path,
                )
                (best_dir / "best_eval_summary.json").write_text(
                    json.dumps(summary, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(
                    "New best model saved:",
                    best_dir,
                    f"(success={success_rate:.1%}, "
                    f"route={route_completion:.1%})",
                )

            if model.num_timesteps >= target_timesteps:
                break

            print("\nReopening training environment...")
            env = _load_normalized_env(config, latest_normalization_path)
            model.set_env(env)

        if not latest_model_path.exists():
            raise FileNotFoundError(latest_model_path)
        if not latest_normalization_path.exists():
            raise FileNotFoundError(latest_normalization_path)

        if best_score is not None:
            # Publish the best held-out checkpoint as the final artifact.
            # The latest policy can be worse after another PPO chunk, and a
            # high success rate matters more than the raw last timestep.
            shutil.copy2(best_model_path, final_model_path)
            shutil.copy2(best_normalization_path, final_normalization_path)
            final_source = "best held-out checkpoint"
        else:
            shutil.copy2(latest_model_path, final_model_path)
            shutil.copy2(latest_normalization_path, final_normalization_path)
            final_source = "latest checkpoint"

        print("\nTraining completed!")
        print(f"\nFinal model saved from {final_source}:", final_model_path)
        print("Normalization saved:", final_normalization_path)

        if best_score is not None:
            print(
                "Best validation result: "
                f"success={best_success_rate:.1%}, "
                f"route={best_route_completion:.1%}, "
                f"reward={best_mean_reward:.2f}"
            )

        final_test_summary = None
        if config.final_test_enabled:
            # Final test uses a disjoint seed range and never influences
            # checkpoint selection.  Stop every training renderer first.
            if env is not None:
                env.close()
                env = None
            test_dir = config.log_dir / "final_test"
            print(
                "\nRunning final held-out test on seed range "
                f"{config.test_start_seed}.."
                f"{config.test_start_seed + config.test_episodes - 1}..."
            )
            final_test_summary = _run_heldout_evaluation(
                config,
                model_path=final_model_path,
                vecnormalize_path=final_normalization_path,
                output_dir=test_dir,
                config_path=config_path,
                start_seed=config.test_start_seed,
                episodes=config.test_episodes,
            )
            test_metrics = final_test_summary["metrics"]
            print(
                "Final test: "
                f"success={test_metrics['success_rate']}, "
                f"route={test_metrics['route_completion']['mean']}, "
                f"collision={test_metrics['collision_rate']}, "
                f"out_of_road={test_metrics['out_of_road_rate']}"
            )

        if config.export_bundle:
            bundle_dir = export_bundle(
                config,
                model_path=final_model_path,
                vecnormalize_path=final_normalization_path,
                metadata={
                    "total_timesteps": model.num_timesteps,
                    "best_validation_reward": (
                        best_mean_reward
                        if best_score is not None
                        else None
                    ),
                    "best_validation_success_rate": best_success_rate,
                    "best_validation_route_completion": best_route_completion,
                    "final_test_summary": final_test_summary,
                },
            )
            print("Bundle exported:", bundle_dir)

        print("Total trained timesteps:", model.num_timesteps)

    finally:
        if env is not None:
            env.close()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)

            print("\nGPU Memory Summary:")
            print(f"Allocated VRAM: {allocated:.2f} GB")
            print(f"Reserved VRAM: {reserved:.2f} GB")

        print("\nEnvironment closed.")


if __name__ == "__main__":
    train()

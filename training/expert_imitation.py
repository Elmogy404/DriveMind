"""Utilities for behaviour cloning / DAgger of the 275-d MetaDrive expert.

The learned student is an SB3 ``PPO`` model with an ``MlpPolicy`` (tanh MLP),
so the exact same artifact can be evaluated by ``evaluation.evaluate_ppo``
without a custom inference path.  Only the policy network is trained by
supervised MSE in this module; the PPO critic remains untouched unless a later
PPO fine-tuning stage is used.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environments.expert_observation import EXPERT_OBSERVATION_DIM
from environments.safety import (
    DEFAULT_SHIELD_BRAKE_THROTTLE,
    collision_shield_triggered,
)
from training.config import TrainingConfig


class _BoxDummyEnv(gym.Env):
    """Tiny env used only to give SB3/VecNormalize the right spaces."""

    metadata = {"render_modes": []}

    def __init__(self, obs_dim: int = EXPERT_OBSERVATION_DIM):
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(int(obs_dim),),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(self.observation_space.shape, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


def make_box_vecnormalize(
    mean: np.ndarray,
    var: np.ndarray,
    count: float,
    *,
    clip_obs: float = 10.0,
    epsilon: float = 1e-8,
) -> VecNormalize:
    """Create a VecNormalize object carrying Box observation statistics."""
    venv = DummyVecEnv([lambda: _BoxDummyEnv()])
    vec = VecNormalize(
        venv,
        training=False,
        norm_obs=True,
        norm_reward=False,
        norm_obs_keys=None,
        clip_obs=clip_obs,
        epsilon=epsilon,
    )
    vec.obs_rms.mean = np.asarray(mean, dtype=np.float64).copy()
    vec.obs_rms.var = np.asarray(var, dtype=np.float64).copy()
    vec.obs_rms.count = float(count)
    return vec


def save_box_vecnormalize(
    path: Path,
    mean: np.ndarray,
    var: np.ndarray,
    count: float,
    *,
    clip_obs: float = 10.0,
    epsilon: float = 1e-8,
) -> Path:
    vector = make_box_vecnormalize(
        mean,
        var,
        count,
        clip_obs=clip_obs,
        epsilon=epsilon,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(vector, handle)
    return path


def load_box_normalizer(path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return ``(mean, var, clip_obs, epsilon)`` from a saved Box VecNormalize."""
    with Path(path).open("rb") as handle:
        vector = pickle.load(handle)
    if isinstance(vector.obs_rms, dict):
        raise ValueError(
            f"{path} contains per-key Dict statistics; expected a single Box."
        )
    return (
        np.asarray(vector.obs_rms.mean, dtype=np.float64),
        np.asarray(vector.obs_rms.var, dtype=np.float64),
        float(getattr(vector, "clip_obs", 10.0)),
        float(getattr(vector, "epsilon", 1e-8)),
    )


def normalize_obs(
    obs: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    *,
    clip_obs: float = 10.0,
    epsilon: float = 1e-8,
) -> np.ndarray:
    normalized = (np.asarray(obs, dtype=np.float32) - mean) / np.sqrt(
        var + epsilon
    )
    return np.clip(normalized, -clip_obs, clip_obs).astype(np.float32)


@dataclass
class DemoData:
    observations: np.ndarray
    actions: np.ndarray
    metadata: list[dict[str, Any]]
    weights: np.ndarray


def load_demonstrations(
    directories: Sequence[Path],
    *,
    include_failures: bool = True,
    max_files: Optional[int] = None,
    apply_shield_teacher: bool = False,
    triggered_weight: float = 1.0,
) -> DemoData:
    """Load demonstration files, optionally relabelling with the safety shield.

    When ``apply_shield_teacher`` is true, every stored action is passed
    through :func:`environments.safety.apply_collision_shield` using the
    stored 275-d observation.  Triggered samples receive ``triggered_weight``
    so the rare defensive-braking behaviour is not washed out by the dominant
    normal-driving transitions.
    """
    files: list[Path] = []
    for directory in directories:
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        files.extend(sorted(directory.glob("*.npz")))
    if max_files is not None:
        files = files[: int(max_files)]
    if not files:
        raise FileNotFoundError(
            "No demonstration .npz files found in "
            + ", ".join(str(Path(item)) for item in directories)
        )

    observations = []
    actions = []
    weights = []
    metadata: list[dict[str, Any]] = []
    for path in files:
        with np.load(path, allow_pickle=True) as data:
            keys = set(data.files)
            obs_key = "observation" if "observation" in keys else "obs"
            if obs_key not in keys or "action" not in keys:
                continue
            obs = np.asarray(data[obs_key], dtype=np.float32)
            act = np.asarray(data["action"], dtype=np.float32)
            if obs.ndim != 2 or obs.shape[1] != EXPERT_OBSERVATION_DIM:
                raise ValueError(
                    f"{path}: expected observations (T, {EXPERT_OBSERVATION_DIM}), "
                    f"got {obs.shape}."
                )
            if act.ndim != 2 or act.shape != (obs.shape[0], 2):
                raise ValueError(
                    f"{path}: expected actions ({obs.shape[0]}, 2), got {act.shape}."
                )
            success = (
                bool(data["success"])
                if "success" in keys
                else True
            )
            if not include_failures and not success:
                continue
            route = (
                float(data["route_completion"])
                if "route_completion" in keys
                else None
            )
            reason = (
                str(data["termination_reason"])
                if "termination_reason" in keys
                else None
            )
            shield_triggers = 0
            if apply_shield_teacher:
                mask = np.fromiter(
                    (
                        collision_shield_triggered(row)
                        for row in obs
                    ),
                    dtype=bool,
                    count=obs.shape[0],
                )
                shield_triggers = int(np.sum(mask))
                if shield_triggers:
                    act = act.copy()
                    act[mask, 1] = np.minimum(
                        act[mask, 1], DEFAULT_SHIELD_BRAKE_THROTTLE
                    )
                file_weights = np.where(
                    mask, float(triggered_weight), 1.0
                ).astype(np.float32)
            else:
                file_weights = np.ones(obs.shape[0], dtype=np.float32)

            observations.append(obs)
            actions.append(act)
            weights.append(file_weights)
            metadata.append(
                {
                    "file": str(path),
                    "episodes": 1,
                    "steps": int(obs.shape[0]),
                    "success": success,
                    "route_completion": route,
                    "termination_reason": reason,
                    "shield_triggered": shield_triggers,
                }
            )

    if not observations:
        raise RuntimeError(
            "No usable demonstration files left after filtering. "
            "Try --include-failures or collect more episodes."
        )

    return DemoData(
        observations=np.concatenate(observations, axis=0),
        actions=np.concatenate(actions, axis=0),
        weights=np.concatenate(weights, axis=0),
        metadata=metadata,
    )


def fit_observation_stats(observations: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] != EXPERT_OBSERVATION_DIM:
        raise ValueError(f"Expected (N, {EXPERT_OBSERVATION_DIM}) observations, got {obs.shape}.")
    mean = obs.mean(axis=0)
    var = obs.var(axis=0)
    return (
        mean.astype(np.float64),
        np.maximum(var, 1e-8).astype(np.float64),
        float(obs.shape[0]),
    )


def build_v4_ppo(
    *,
    seed: int = 123,
    hidden_sizes: Sequence[int] = (256, 256),
    device: str = "cpu",
) -> PPO:
    dummy = DummyVecEnv([lambda: _BoxDummyEnv()])
    policy_kwargs = {
        "activation_fn": torch.nn.Tanh,
        "net_arch": {
            "pi": list(hidden_sizes),
            "vf": list(hidden_sizes),
        },
    }
    return PPO(
        policy="MlpPolicy",
        env=dummy,
        learning_rate=1e-4,
        n_steps=64,
        batch_size=64,
        n_epochs=1,
        policy_kwargs=policy_kwargs,
        seed=int(seed),
        device=device,
        verbose=0,
    )


def train_bc_epochs(
    model: PPO,
    observations_normalized: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
    weight_decay: float = 0.0,
    seed: int = 123,
    sample_weights: Optional[np.ndarray] = None,
    log: Callable[[str], None] = print,
    save_latest: Optional[Callable[[int, float], None]] = None,
) -> list[float]:
    """Train the actor mean with supervised MSE and return per-epoch losses."""
    if len(observations_normalized) != len(actions):
        raise ValueError("Observations and actions have different lengths.")
    if len(actions) == 0:
        raise ValueError("Cannot train on an empty dataset.")

    rng = np.random.default_rng(seed)
    policy = model.policy
    policy.train()
    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    obs_tensor = torch.from_numpy(
        np.asarray(observations_normalized, dtype=np.float32)
    )
    act_tensor = torch.from_numpy(np.asarray(actions, dtype=np.float32))
    weight_tensor = (
        torch.from_numpy(np.asarray(sample_weights, dtype=np.float32))
        if sample_weights is not None
        else None
    )
    total = len(act_tensor)
    epoch_losses: list[float] = []

    for epoch in range(1, int(epochs) + 1):
        permutation = rng.permutation(total)
        losses: list[float] = []
        for start in range(0, total, int(batch_size)):
            indices = permutation[start : start + int(batch_size)]
            batch_obs = obs_tensor[indices].to(device)
            batch_act = act_tensor[indices].to(device)
            features = policy.extract_features(batch_obs)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            predicted = policy.action_net(latent_pi)
            if weight_tensor is None:
                loss = F.mse_loss(predicted, batch_act)
            else:
                batch_weight = weight_tensor[indices].to(device)
                per_sample = torch.mean((predicted - batch_act) ** 2, dim=1)
                loss = torch.sum(per_sample * batch_weight) / torch.sum(
                    batch_weight
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        epoch_loss = float(np.mean(losses))
        epoch_losses.append(epoch_loss)
        log(f"epoch {epoch}/{epochs} mse={epoch_loss:.8f}")
        if save_latest is not None:
            save_latest(epoch, epoch_loss)
    return epoch_losses


def predict_mean_actions(
    model: PPO,
    observations_normalized: np.ndarray,
    *,
    batch_size: int = 4096,
    device: str = "cpu",
) -> np.ndarray:
    """Deterministic policy mean prediction for normalized observations."""
    policy = model.policy
    policy.set_training_mode(False)
    outputs = []
    obs_tensor = torch.from_numpy(
        np.asarray(observations_normalized, dtype=np.float32)
    )
    with torch.no_grad():
        for start in range(0, len(obs_tensor), int(batch_size)):
            batch = obs_tensor[start : start + int(batch_size)].to(device)
            features = policy.extract_features(batch)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            mean = policy.action_net(latent_pi)
            outputs.append(mean.cpu().numpy())
    return (
        np.concatenate(outputs, axis=0)
        if outputs
        else np.zeros((0, 2), dtype=np.float32)
    )


def eval_mse(
    model: PPO,
    observations_normalized: np.ndarray,
    actions: np.ndarray,
    *,
    device: str = "cpu",
) -> float:
    if len(actions) == 0:
        return float("nan")
    predicted = predict_mean_actions(
        model, observations_normalized, device=device
    )
    return float(np.mean((predicted - actions) ** 2))


def v4_training_config(
    *,
    experiment_name: str = "ppo_expert_v4_lidar_state",
    **overrides: Any,
) -> TrainingConfig:
    defaults: dict[str, Any] = dict(
        experiment_name=experiment_name,
        observation_version="v4",
        reward_version="v2",
        num_envs=3,
        start_seed=4101,
        num_scenarios=10_000,
        map_region_size=1024,
        eval_map_region_size=1024,
        horizon=1500,
        training_speed_governor_mps=6.39,
        eval_speed_governor_mps=6.39,
        reward_target_speed_kmh=23.0,
        reward_min_speed_kmh=12.0,
        reward_safe_speed_kmh=30.0,
        policy_network=[256, 256],
        value_network=[256, 256],
        eval_start_seed=100_000,
        n_eval_episodes=20,
        eval_frequency=50_000,
        checkpoint_frequency=50_000,
        test_start_seed=200_000,
        test_episodes=100,
        final_test_enabled=True,
        total_timesteps=100_000,
    )
    defaults.update(overrides)
    return TrainingConfig(**defaults)


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

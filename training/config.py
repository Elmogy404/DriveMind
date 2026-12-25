from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional
import json


@dataclass
class TrainingConfig:
    # Experiment
    experiment_name: str = "ppo_vision_telemetry_uint8"
    seed: int = 4101

    # Environment
    resume_training: bool = False
    # Optional v2 checkpoint used to warm-start a new v3 sensor-fusion run.
    warm_start_from: Optional[Path] = None
    # Optional matching VecNormalize file.  Restoring this is important: the
    # v2 policy expects normalized telemetry and a fresh v3 run would otherwise
    # start with different input statistics.
    warm_start_vecnormalize_from: Optional[Path] = None
    # "v1" is the legacy image + 6-value telemetry contract.  "v2" adds three
    # local route waypoints and a dedicated navigation encoder.  "v3" adds a
    # compact 60-ray lidar branch.  "v4" is the privileged 275-d MetaDrive
    # LidarStateObservation vector (240 lidar + state + navigation + other
    # vehicles) used by the learned lidar/state student.  "v5" is the pure-RL
    # front-camera + VAE + GPS/IMU + traffic-light + 15-waypoint contract.
    # "v6" keeps all v5 keys and adds a route-aware navigation_planner vector.
    # "v7" keeps v6 and adds a 60-beam lidar vector + compact obstacle features.
    # "v8" keeps v7 and adds explicit lead-vehicle gap/speed/TTC features.
    observation_version: str = "v1"
    # Optional VAE checkpoint used by observation v5/v6/v7/v8.
    vae_checkpoint: Optional[Path] = None
    # "legacy" preserves the original DriveMind/MetaDrive shaping.  "v2"
    # replaces dense driving/speed terms with component-based shaping.
    reward_version: str = "legacy"
    # 3 workers fit the 8 GB WSL instance. Held-out evaluation runs only
    # after the training workers are closed, so it does not add steady-state
    # memory pressure.
    num_envs: int = 3
    start_seed: int = 4101
    # Training pool: seeds 4101..14100. Scenario order is random per reset, so
    # the model sees a broad, changing set of maps instead of 20 fixed ones.
    num_scenarios: int = 10_000
    # Do not cache generated maps. With a large seed pool, caching would retain
    # every map visited and grow RAM without bound. Disabling it costs some
    # reset time but keeps memory flat.
    store_map: bool = False
    # MetaDrive map footprint. 2048 is the wrapper default, but it is memory
    # heavy with multiple workers. 1024 is tested on the 6-8 GB WSL instance;
    # 512 is the safest option.
    map_region_size: int = 1024
    # Maximum agent decisions per episode. A 1000-step horizon is 100 seconds
    # at the 0.1 s decision interval, which can be too short for longer routes.
    # Longer episodes give the policy a chance to finish instead of timing out.
    horizon: int = 1500
    # Small per-step penalty for a nearly stationary car. Without it, standing
    # still can be a local optimum because it avoids terminal risk.
    idle_penalty: float = 0.05
    idle_speed_threshold: float = 1.0
    # Per-unit bonus for positive route-completion progress. This is much
    # smaller per step than the driving reward, but it rewards taking the
    # correct branch at intersections rather than merely moving forward.
    route_progress_reward: float = 100.0
    # One-sided speed shaping. Speeds below the minimum get a small penalty;
    # speeds between the minimum and target earn a bonus that peaks at the
    # target. There is intentionally no penalty above the target, so faster
    # driving is not suppressed.
    speed_min_kmh: float = 12.0
    speed_target_kmh: float = 23.0
    speed_target_reward: float = 0.2
    speed_min_penalty: float = 0.05

    # Reward v2.  These values are used only when reward_version == "v2".
    # Urban deployment uses a 23 km/h target and a 30 km/h safety ceiling;
    # progress saturates at the target and speeding above the safety ceiling
    # is penalized, so the agent has no incentive to exceed it.
    reward_target_speed_kmh: float = 23.0
    reward_min_speed_kmh: float = 12.0
    reward_safe_speed_kmh: float = 30.0
    reward_progress_weight: float = 0.50
    reward_time_penalty: float = 0.02
    reward_lane_penalty: float = 0.05
    reward_low_speed_penalty: float = 0.05
    reward_overspeed_penalty: float = 0.20
    reward_steering_smoothness_penalty: float = 0.05
    reward_steering_deadband: float = 0.05
    reward_success_bonus: float = 100.0
    reward_out_of_road_penalty: float = 20.0
    reward_crash_vehicle_penalty: float = 30.0
    reward_crash_object_penalty: float = 30.0
    reward_crash_sidewalk_penalty: float = 10.0

    # Reward v3 (pure-RL camera/sensor campaign).  Used when reward_version == "v3".
    reward_v3_target_speed_kmh: float = 25.0
    reward_v3_min_speed_kmh: float = 20.0
    reward_v3_max_speed_kmh: float = 35.0
    reward_v3_progress_weight: float = 0.50
    reward_v3_speed_reward: float = 0.10
    reward_v3_time_penalty: float = 0.01
    reward_v3_lane_penalty: float = 0.10
    reward_v3_heading_penalty: float = 0.10
    reward_v3_stop_penalty: float = 0.20
    reward_v3_overspeed_penalty: float = 0.30
    reward_v3_steering_smoothness_penalty: float = 0.02
    reward_v3_steering_deadband: float = 0.05
    reward_v3_yaw_rate_penalty: float = 0.0
    reward_v3_red_light_penalty: float = 20.0
    reward_v3_success_bonus: float = 100.0
    reward_v3_out_of_road_penalty: float = 20.0
    reward_v3_crash_vehicle_penalty: float = 30.0
    reward_v3_crash_object_penalty: float = 30.0
    reward_v3_crash_sidewalk_penalty: float = 10.0
    reward_v3_lead_following_penalty: float = 0.0
    reward_v3_lead_safe_headway_s: float = 2.0
    reward_v3_lead_min_gap_m: float = 3.0

    # Navigation observation v2.
    waypoint_scale_m: float = 100.0

    # Sensor-fusion observation v3.  MetaDrive's default lidar sensor is
    # queried directly; these values only control the compact observation.
    lidar_num_lasers: int = 60
    lidar_distance_m: float = 50.0
    # Optional training-time / held-out-evaluation speed governor.  Applying
    # the same cap in both keeps the evaluated regime identical to training.
    training_speed_governor_mps: Optional[float] = None
    eval_speed_governor_mps: Optional[float] = None


    # PPO. The smaller learning rate and epoch count are deliberate: the
    # first long run improved through ~50k steps and then collapsed into a
    # near-stationary policy, so the resumed run updates more conservatively.
    total_timesteps: int = 200_000
    learning_rate: float = 1e-4
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    # Optional PPO exploration/action-distribution controls. gSDE with
    # squash_output=True keeps actions smoothly inside the Box bounds instead
    # of clipping an unbounded Gaussian at the limits.
    use_sde: bool = False
    sde_sample_freq: int = -1
    log_std_init: float = 0.0
    use_expln: bool = False
    squash_output: bool = False
    target_kl: Optional[float] = None

    # Network
    policy_network: list = field(
        default_factory=lambda: [128, 64]
    )
    value_network: list = field(
        default_factory=lambda: [128, 64]
    )
    features_dim: int = 256

    # Normalization
    normalize_observations: bool = True
    normalize_rewards: bool = False
    clip_obs: float = 10.0

    # Checkpoints and evaluation. Frequencies are in environment steps.
    checkpoint_frequency: int = 50_000
    eval_enabled: bool = True
    eval_frequency: int = 50_000
    n_eval_episodes: int = 10
    # Validation seeds used for checkpoint selection during training.  Final
    # held-out test seeds are disjoint from both training and validation.
    eval_start_seed: int = 100_000
    test_start_seed: int = 200_000
    test_episodes: int = 100
    final_test_enabled: bool = True
    # Evaluate on the same map size as training. The eval worker is created
    # only for the duration of an evaluation, so the memory cost is transient.
    eval_map_region_size: int = 1024
    eval_deterministic: bool = True

    # Final artifact bundle.
    export_bundle: bool = True

    # Paths
    project_dir: Path = Path(__file__).resolve().parent.parent

    @property
    def checkpoint_dir(self):
        return self.project_dir / "checkpoints" / self.experiment_name

    @property
    def log_dir(self):
        return self.project_dir / "logs" / self.experiment_name

    @property
    def tensorboard_dir(self):
        return self.log_dir / "tensorboard"

    @property
    def bundles_dir(self):
        return self.project_dir / "bundles"

    @property
    def run_config_path(self):
        return self.checkpoint_dir / "run_config.json"

    def create_directories(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        self.bundles_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of every effective setting."""
        payload: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Path):
                value = str(value)
            payload[item.name] = value
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TrainingConfig":
        """Build a config from :meth:`to_dict` output.

        Unknown keys are ignored so a snapshot written by a slightly newer
        version remains loadable.  Path-valued fields are converted back to
        ``Path`` objects.
        """
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"TrainingConfig payload must be a mapping, got {type(payload).__name__}"
            )
        known = {item.name for item in fields(cls)}
        path_fields = {
            "warm_start_from",
            "warm_start_vecnormalize_from",
            "vae_checkpoint",
            "project_dir",
        }
        values: dict[str, Any] = {}
        for key, value in payload.items():
            if key not in known:
                continue
            if key in path_fields and value is not None:
                value = Path(value)
            values[key] = value
        return cls(**values)

    def save_json(self, path: Optional[Path] = None) -> Path:
        """Write the effective config snapshot to ``run_config.json``."""
        target = Path(path) if path is not None else self.run_config_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_json(cls, path: Path) -> "TrainingConfig":
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )


if __name__ == "__main__":
    config = TrainingConfig()

    config.create_directories()

    print("Experiment:", config.experiment_name)
    print("Total timesteps:", config.total_timesteps)
    print("Learning rate:", config.learning_rate)
    print("Checkpoint directory:", config.checkpoint_dir)
    print("TensorBoard directory:", config.tensorboard_dir)

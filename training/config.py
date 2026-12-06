from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainingConfig:
    # Experiment
    experiment_name: str = "ppo_vision_telemetry_uint8"
    seed: int = 4101

    # Environment
    resume_training: bool = False
    # 2 workers is the known-stable SubprocVecEnv configuration on the WSL2
    # machine. Raise it only after benchmarking memory on the target machine.
    num_envs: int = 2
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


    # PPO
    total_timesteps: int = 5120
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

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

    # Checkpoints
    checkpoint_frequency: int = 2_000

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

    def create_directories(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    config = TrainingConfig()

    config.create_directories()

    print("Experiment:", config.experiment_name)
    print("Total timesteps:", config.total_timesteps)
    print("Learning rate:", config.learning_rate)
    print("Checkpoint directory:", config.checkpoint_dir)
    print("TensorBoard directory:", config.tensorboard_dir)

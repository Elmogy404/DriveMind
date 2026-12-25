from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from gymnasium import spaces

from environments import DriveMindEnv
from environments.expert_observation import EXPERT_OBSERVATION_DIM
from environments.reward import RewardV2Config
from environments.reward_v3 import RewardV3Config
from environments.rl_observation import (
    V5_GPS_IMU_DIM,
    V5_TRAFFIC_LIGHT_DIM,
    V5_WAYPOINT_SHAPE,
)
from environments.navigation_planner import NAV_PLANNER_DIM
from environments.obstacle_observation import OBSTACLE_FEATURE_DIM
from environments.lead_vehicle_observation import LEAD_VEHICLE_DIM
from environments.rl_v5_env import RLV5Env
from environments.rl_v6_env import RLV6Env
from environments.rl_v7_env import RLV7Env
from environments.rl_v8_env import RLV8Env
from training.config import TrainingConfig
from vision.contract import (
    PPO_IMAGE_SHAPE,
    PPO_LIDAR_SHAPE,
    PPO_NAVIGATION_SHAPE,
    PPO_TELEMETRY_DIM,
    PPO_TELEMETRY_DIM_V2,
)


def _reward_config(config: TrainingConfig) -> RewardV2Config:
    return RewardV2Config(
        target_speed_kmh=config.reward_target_speed_kmh,
        min_speed_kmh=config.reward_min_speed_kmh,
        safe_speed_kmh=config.reward_safe_speed_kmh,
        progress_weight=config.reward_progress_weight,
        time_penalty=config.reward_time_penalty,
        lane_penalty=config.reward_lane_penalty,
        low_speed_penalty=config.reward_low_speed_penalty,
        overspeed_penalty=config.reward_overspeed_penalty,
        steering_smoothness_penalty=config.reward_steering_smoothness_penalty,
        steering_deadband=config.reward_steering_deadband,
        success_bonus=config.reward_success_bonus,
        out_of_road_penalty=config.reward_out_of_road_penalty,
        crash_vehicle_penalty=config.reward_crash_vehicle_penalty,
        crash_object_penalty=config.reward_crash_object_penalty,
        crash_sidewalk_penalty=config.reward_crash_sidewalk_penalty,
    )


def _reward_v3_config(config: TrainingConfig) -> RewardV3Config:
    return RewardV3Config(
        target_speed_kmh=config.reward_v3_target_speed_kmh,
        min_speed_kmh=config.reward_v3_min_speed_kmh,
        max_speed_kmh=config.reward_v3_max_speed_kmh,
        progress_weight=config.reward_v3_progress_weight,
        speed_reward=config.reward_v3_speed_reward,
        time_penalty=config.reward_v3_time_penalty,
        lane_penalty=config.reward_v3_lane_penalty,
        heading_penalty=config.reward_v3_heading_penalty,
        stop_penalty=config.reward_v3_stop_penalty,
        overspeed_penalty=config.reward_v3_overspeed_penalty,
        steering_smoothness_penalty=config.reward_v3_steering_smoothness_penalty,
        steering_deadband=config.reward_v3_steering_deadband,
        yaw_rate_penalty=config.reward_v3_yaw_rate_penalty,
        red_light_penalty=config.reward_v3_red_light_penalty,
        success_bonus=config.reward_v3_success_bonus,
        out_of_road_penalty=config.reward_v3_out_of_road_penalty,
        crash_vehicle_penalty=config.reward_v3_crash_vehicle_penalty,
        crash_object_penalty=config.reward_v3_crash_object_penalty,
        crash_sidewalk_penalty=config.reward_v3_crash_sidewalk_penalty,
        lead_following_penalty=config.reward_v3_lead_following_penalty,
        lead_safe_headway_s=config.reward_v3_lead_safe_headway_s,
        lead_min_gap_m=config.reward_v3_lead_min_gap_m,
    )


def make_env(config=None):
    if config is None:
        config = TrainingConfig()

    if config.observation_version not in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"):
        raise ValueError(
            "observation_version must be 'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7' or 'v8', got "
            f"{config.observation_version!r}"
        )
    if config.reward_version not in ("legacy", "v2", "v3"):
        raise ValueError(
            "reward_version must be 'legacy', 'v2' or 'v3', got "
            f"{config.reward_version!r}"
        )

    expert_observation = config.observation_version == "v4"
    navigation_observation = config.observation_version in ("v2", "v3")
    lidar_observation = config.observation_version == "v3"
    is_v5 = config.observation_version in ("v5", "v6", "v7", "v8")
    is_v6 = config.observation_version in ("v6", "v7", "v8")
    is_v7 = config.observation_version in ("v7", "v8")
    is_v8 = config.observation_version == "v8"

    def _init():
        common = dict(
            num_scenarios=config.num_scenarios,
            start_seed=config.start_seed,
            store_map=config.store_map,
            map_region_size=config.map_region_size,
            horizon=config.horizon,
        )
        if is_v5:
            if is_v8:
                env_cls = RLV8Env
            elif is_v7:
                env_cls = RLV7Env
            elif is_v6:
                env_cls = RLV6Env
            else:
                env_cls = RLV5Env
            vae_kwargs = dict(
                idle_penalty=config.idle_penalty,
                idle_speed_threshold=config.idle_speed_threshold,
                route_progress_reward=config.route_progress_reward,
                speed_min_kmh=config.speed_min_kmh,
                speed_target_kmh=config.speed_target_kmh,
                speed_target_reward=config.speed_target_reward,
                speed_min_penalty=config.speed_min_penalty,
                reward_version=config.reward_version,
                reward_v3_config=(
                    _reward_v3_config(config)
                    if config.reward_version == "v3"
                    else None
                ),
                speed_governor_mps=config.training_speed_governor_mps,
                waypoint_scale_m=config.waypoint_scale_m,
            )
            if is_v7:
                vae_kwargs["lidar_num_lasers"] = config.lidar_num_lasers
                vae_kwargs["lidar_distance_m"] = config.lidar_distance_m
            env = env_cls(common, **vae_kwargs)
            required = {
                "image": (84, 84, 3, 1),
                "telemetry": (PPO_TELEMETRY_DIM_V2,),
                "waypoints": V5_WAYPOINT_SHAPE,
                "gps_imu": (V5_GPS_IMU_DIM,),
                "traffic_light": (V5_TRAFFIC_LIGHT_DIM,),
            }
            if is_v6:
                required["navigation_planner"] = (NAV_PLANNER_DIM,)
            if is_v7:
                required["lidar"] = (config.lidar_num_lasers,)
                required["obstacle_features"] = (OBSTACLE_FEATURE_DIM,)
            if is_v8:
                required["lead_vehicle"] = (LEAD_VEHICLE_DIM,)
            actual = {
                key: tuple(env.observation_space[key].shape)
                for key in required
            }
            if actual != required:
                env.close()
                label = (
                    "v8" if is_v8 else ("v7" if is_v7 else ("v6" if is_v6 else "v5"))
                )
                raise ValueError(
                    f"Observation {label} contract mismatch: expected {required}, got {actual}."
                )
            return env

        env = DriveMindEnv(
            common,
           idle_penalty=config.idle_penalty,
           idle_speed_threshold=config.idle_speed_threshold,
           route_progress_reward=config.route_progress_reward,
           speed_min_kmh=config.speed_min_kmh,
           speed_target_kmh=config.speed_target_kmh,
           speed_target_reward=config.speed_target_reward,
           speed_min_penalty=config.speed_min_penalty,
           reward_version=config.reward_version,
           reward_config=(
               _reward_config(config)
               if config.reward_version == "v2"
               else None
           ),
           reward_v3_config=(
               _reward_v3_config(config)
               if config.reward_version == "v3"
               else None
           ),
           navigation_observation=navigation_observation,
           lidar_observation=lidar_observation,
           lidar_num_lasers=config.lidar_num_lasers,
           lidar_distance_m=config.lidar_distance_m,
           speed_governor_mps=config.training_speed_governor_mps,
           waypoint_scale_m=config.waypoint_scale_m,
           expert_observation=expert_observation)

        if expert_observation:
            if not isinstance(env.observation_space, spaces.Box) or tuple(
                env.observation_space.shape
            ) != (EXPERT_OBSERVATION_DIM,):
                env.close()
                raise ValueError(
                    "Observation v4 must produce a Box"
                    f"({EXPERT_OBSERVATION_DIM},) vector, got "
                    f"{env.observation_space}."
                )
            return env

        image_shape = tuple(env.observation_space["image"].shape)
        if image_shape != PPO_IMAGE_SHAPE:
            env.close()
            raise ValueError(
                f"PPO training is locked to image shape {PPO_IMAGE_SHAPE}, "
                f"but the environment produced {image_shape}. Change "
                "vision.contract.PPO_IMAGE_SHAPE only together with the CNN "
                "and retrain the model."
            )

        expected_telemetry = (
            PPO_TELEMETRY_DIM_V2
            if navigation_observation
            else PPO_TELEMETRY_DIM
        )
        telemetry_shape = tuple(env.observation_space["telemetry"].shape)
        if telemetry_shape != (expected_telemetry,):
            env.close()
            raise ValueError(
                f"PPO training expected telemetry shape "
                f"({expected_telemetry},), got {telemetry_shape}."
            )

        if navigation_observation:
            nav_shape = tuple(env.observation_space["navigation"].shape)
            if nav_shape != PPO_NAVIGATION_SHAPE:
                env.close()
                raise ValueError(
                    f"PPO training expected navigation shape "
                    f"{PPO_NAVIGATION_SHAPE}, got {nav_shape}."
                )

        if lidar_observation:
            lidar_shape = tuple(env.observation_space["lidar"].shape)
            if lidar_shape != PPO_LIDAR_SHAPE:
                env.close()
                raise ValueError(
                    f"PPO training expected lidar shape "
                    f"{PPO_LIDAR_SHAPE}, got {lidar_shape}."
                )

        return env

    return _init


def create_training_venv(config=None):
    """Create the raw vectorized training env without VecNormalize.

    Keeping the raw env separate lets the chunked trainer stop all MetaDrive
    renderers before evaluation, then reopen a fresh vector env and restore the
    saved observation normalization statistics.
    """
    if config is None:
        config = TrainingConfig()

    env_fns = [
        make_env(config)
        for _ in range(config.num_envs)
    ]

    if config.num_envs == 1:
        return DummyVecEnv(env_fns)

    # One MetaDrive instance per worker process. "spawn" matches the
    # benchmark configuration that is known to work on WSL2.
    return SubprocVecEnv(env_fns, start_method="spawn")


def create_training_env(config=None):
    if config is None:
        config = TrainingConfig()

    vec_env = create_training_venv(config)
    # v4 is a flat Box observation; VecNormalize then normalizes the entire
    # vector (norm_obs_keys must remain None).  Dict observations continue to
    # normalize only telemetry, leaving uint8 pixels untouched.
    if config.observation_version == "v4":
        norm_obs_keys = None
    elif config.observation_version in ("v5", "v6", "v7", "v8"):
        norm_obs_keys = [
            "telemetry",
            "waypoints",
            "gps_imu",
            "traffic_light",
        ]
        if config.observation_version in ("v6", "v7", "v8"):
            norm_obs_keys.append("navigation_planner")
        if config.observation_version in ("v7", "v8"):
            norm_obs_keys.append("obstacle_features")
        if config.observation_version == "v8":
            norm_obs_keys.append("lead_vehicle")
    else:
        norm_obs_keys = ["telemetry"]

    env = VecNormalize(
        vec_env,
        training=True,
        norm_obs=config.normalize_observations,
        norm_reward=config.normalize_rewards,
        norm_obs_keys=norm_obs_keys,
        clip_obs=config.clip_obs,
        epsilon=1e-8,
    )

    return env


if __name__ == "__main__":
    import numpy as np

    config = TrainingConfig()
    env = create_training_env(config)

    try:
        obs = env.reset()

        print("Starting telemetry normalization test...")

        for step in range(100):
            action = np.stack([
                env.action_space.sample()
                for _ in range(config.num_envs)
            ])

            obs, rewards, dones, infos = env.step(action)

            if step % 20 == 0:
                print(f"\nStep: {step}")
                print("Normalized telemetry:", obs["telemetry"])
                print("Running mean:", env.obs_rms["telemetry"].mean)
                print("Running variance:", env.obs_rms["telemetry"].var)

        print("\nNormalization test completed!")

    finally:
        env.close()

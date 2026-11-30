from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from training_env import make_env

CHECKPOINT_DIR = "checkpoints"

base_env = DummyVecEnv([make_env])

env = VecNormalize.load(
    f"{CHECKPOINT_DIR}/vecnormalize.pkl",
    base_env
)

env.training = False
env.norm_reward = False

model = PPO.load(
    f"{CHECKPOINT_DIR}/drivemind_ppo",
    env=env
)

obs = env.reset()

action, _ = model.predict(obs, deterministic=True)

print("Loaded timesteps:", model.num_timesteps)
print("Action:", action)
print("Action shape:", action.shape)

assert action.shape == (1, 2)

print("CHECKPOINT VERIFICATION PASSED!")

env.close()


"""Discrete action wrapper for DQN.

Maps 9 discrete actions to the continuous [steering, throttle_brake]
action space used by DriveMindEnv.
"""

from __future__ import annotations

import numbers

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DiscreteActionWrapper(gym.ActionWrapper):
    """Convert Discrete(9) actions into continuous MetaDrive actions."""

    ACTION_MAP = (
        (-1.0, -1.0),  # 0: Left + Brake
        (-1.0,  0.0),  # 1: Left + Neutral
        (-1.0,  1.0),  # 2: Left + Accelerate
        ( 0.0, -1.0),  # 3: Straight + Brake
        ( 0.0,  0.0),  # 4: Straight + Neutral
        ( 0.0,  1.0),  # 5: Straight + Accelerate
        ( 1.0, -1.0),  # 6: Right + Brake
        ( 1.0,  0.0),  # 7: Right + Neutral
        ( 1.0,  1.0),  # 8: Right + Accelerate
    )

    def __init__(self, env: gym.Env):
        super().__init__(env)

        if not isinstance(env.action_space, spaces.Box):
            raise TypeError(
                "DiscreteActionWrapper requires a continuous Box action space."
            )

        if env.action_space.shape != (2,):
            raise ValueError(
                f"Expected action shape (2,), got {env.action_space.shape}."
            )

        if not (
            np.all(env.action_space.low <= -1.0)
            and np.all(env.action_space.high >= 1.0)
        ):
            raise ValueError(
                "Underlying action space must support values in [-1, 1]."
            )

        self.action_space = spaces.Discrete(len(self.ACTION_MAP))

    def action(self, action: int) -> np.ndarray:
        """Map a discrete action ID to [steering, throttle_brake]."""

        if isinstance(action, (bool, np.bool_)) or not isinstance(
            action, numbers.Integral
        ):
            raise ValueError(
                f"Action must be an integer from 0 to 8, got {action!r}."
            )

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError(
                f"Action must be in [0, 8], got {action}."
            )

        return np.asarray(self.ACTION_MAP[action], dtype=np.float32)

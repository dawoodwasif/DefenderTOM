"""Base class for all attackers."""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseAttacker(ABC):
    """All attackers expose act(obs) -> int."""

    def __init__(self, env, seed: int = 0):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.num_actions = env.num_attacker_actions
        self.obs_dim = env.attacker_obs_dim

    @abstractmethod
    def act(self, obs: np.ndarray) -> int: ...

    def reset(self) -> None:
        """Called at the start of each episode."""
        pass

    def observe_step(self, obs: np.ndarray, reward: float, terminated: bool) -> None:
        """Allow stateful attackers to update internal state."""
        pass

"""Base class for defender agents.

All agents expose:
  - act(obs) -> int
  - update(trajectory) -> dict of training metrics
  - save(path), load(path)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    terminated: bool
    done: bool = False  # v3: episode boundary = terminated OR truncated
    log_prob: float = 0.0
    value: float = 0.0
    info: dict[str, Any] | None = None


class BaseAgent(ABC):
    def __init__(self, env, device: str = "cpu", seed: int = 0):
        self.env = env
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.obs_dim = env.defender_obs_dim
        self.num_actions = env.num_defender_actions

    @abstractmethod
    def act(self, obs: np.ndarray, training: bool = True) -> tuple[int, dict[str, Any]]:
        """Returns (action, info_dict). info_dict may contain log_prob, value, beliefs, etc."""

    @abstractmethod
    def update(self, transitions: list[Transition]) -> dict[str, float]:
        """Performs one PPO update. Returns metrics."""

    def save(self, path: str) -> None:
        state = self._state_dict()
        torch.save(state, path)

    def load(self, path: str) -> None:
        # weights_only=False because our checkpoints include numpy arrays
        # (e.g. target_b1 snapshot). All checkpoints written by save() are
        # trusted local files in this codebase.
        state = torch.load(path, map_location=self.device, weights_only=False)
        self._load_state_dict(state)

    def _state_dict(self) -> dict[str, Any]:
        # Subclasses override.
        return {}

    def _load_state_dict(self, state: dict[str, Any]) -> None:
        pass

    def reset_episode(self) -> None:
        """Hook called at episode start; subclasses may override."""
        pass

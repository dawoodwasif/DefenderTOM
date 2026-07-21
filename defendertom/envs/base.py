"""Abstract base for intrusion-response environments.

Both environments expose the same API: a two-player partially observable
game with separate defender and attacker observation channels. The attacker
is *not* part of the env — it's an external agent that calls step() too.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class EnvStep:
    """One step's worth of data, partitioned by recipient."""
    defender_obs: np.ndarray
    attacker_obs: np.ndarray
    defender_reward: float
    attacker_reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class IRSEnv(ABC):
    """Two-player IRS environment.

    Conventions:
      * The defender always acts first in a step; the attacker observes
        the result and acts second. This matches the paper's setting
        where the defender plans against the attacker's response.
      * Observation-shaping defender actions affect the attacker's
        observation function but may leave the world state unchanged.
        The base class supports this by routing such actions through
        a separate `apply_observation_shaping` hook.
    """

    # ----- properties subclasses must define -----

    @property
    @abstractmethod
    def defender_obs_dim(self) -> int: ...

    @property
    @abstractmethod
    def attacker_obs_dim(self) -> int: ...

    @property
    @abstractmethod
    def num_defender_actions(self) -> int:
        """Total |A_def U A_obs|."""

    @property
    @abstractmethod
    def num_attacker_actions(self) -> int: ...

    @property
    @abstractmethod
    def obs_shaping_actions(self) -> list[int]:
        """Indices in [0, num_defender_actions) that are observation-shaping."""

    @property
    def attacker_type(self) -> int:
        """Optional discrete type label; used to ground belief b^0."""
        return 0

    # ----- core API -----

    @abstractmethod
    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (defender_obs, attacker_obs)."""

    @abstractmethod
    def step(self, defender_action: int, attacker_action: int) -> EnvStep:
        """Apply one joint action."""

    # ----- helpers -----

    def is_obs_shaping(self, action: int) -> bool:
        return action in self.obs_shaping_actions

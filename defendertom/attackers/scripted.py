"""Level-0 attacker: scripted, no beliefs.

Behavior: scan-then-exploit a random target. Reflects the standard CAGE-4
red agent style.
"""
from __future__ import annotations

import numpy as np

from defendertom.attackers.base import BaseAttacker


class Level0Attacker(BaseAttacker):
    def __init__(self, env, seed: int = 0):
        super().__init__(env, seed)
        # Heuristic: env has num_attacker_actions actions, conventionally
        # arranged as [scan_0..scan_{N-1}, exploit_0..exploit_{N-1}, ..., wait]
        self.phase = "scan"
        self.target: int | None = None
        # Infer N (number of targets) by halving the action space minus wait.
        # Most envs use 2N + 1 or 2N + 2.
        N_candidate = (self.num_actions - 1) // 2
        self.N = N_candidate
        self.scan_counter = 0

    def reset(self) -> None:
        self.phase = "scan"
        self.target = int(self.rng.integers(0, self.N))
        self.scan_counter = 0

    def act(self, obs: np.ndarray) -> int:
        if self.phase == "scan":
            self.scan_counter += 1
            action = self.target  # scan target
            if self.scan_counter >= 2:
                self.phase = "exploit"
            return int(action)
        else:
            # Exploit target then occasionally pivot.
            if self.rng.random() < 0.15:
                # Pick a new target.
                self.target = int(self.rng.integers(0, self.N))
                self.phase = "scan"
                self.scan_counter = 0
                return self.target
            return int(self.N + self.target)  # exploit target

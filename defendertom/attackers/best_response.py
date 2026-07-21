"""Level-1 attacker: best-responds to a fixed defender model.

Maintains a POMDP belief over network state (compromise probabilities)
based on its own scan results, and chooses the action with highest
expected immediate value under a fixed defender model. No recursion
over defender beliefs.
"""
from __future__ import annotations

import numpy as np

from defendertom.attackers.base import BaseAttacker


class Level1Attacker(BaseAttacker):
    def __init__(self, env, seed: int = 0, lookahead: int = 1, scan_decay: float = 0.9):
        super().__init__(env, seed)
        self.N = (self.num_actions - 1) // 2
        self.lookahead = lookahead
        self.scan_decay = scan_decay
        # Belief over per-target compromise progress.
        self.belief_compromise = np.zeros(self.N)
        self.belief_scanned = np.zeros(self.N)

    def reset(self) -> None:
        self.belief_compromise[:] = 0.0
        self.belief_scanned[:] = 0.0

    def _update_belief(self, obs: np.ndarray) -> None:
        # The first N entries of attacker obs are banner / scan view;
        # we use a generic shape: assume the second block (indices N:2N)
        # carries scan results in [-1, 1].
        if len(obs) >= 2 * self.N:
            scan_block = obs[self.N : 2 * self.N]
            # -1 means not scanned recently.
            mask = scan_block >= 0
            self.belief_scanned = np.where(mask, 1.0, self.belief_scanned * self.scan_decay)
            self.belief_compromise = np.where(mask, np.maximum(scan_block, 0), self.belief_compromise)

    def _action_values(self) -> np.ndarray:
        """Heuristic Q-values for each action under best-response assumption."""
        Q = np.zeros(self.num_actions)
        # Scan actions: value is information gain about uncertain targets.
        for i in range(self.N):
            uncertainty = 1.0 - self.belief_scanned[i]
            Q[i] = 0.3 * uncertainty
        # Exploit actions: expected progress, higher if scanned and not already compromised.
        for i in range(self.N):
            progress = self.belief_compromise[i]
            if progress >= 1.0:  # already maxed
                Q[self.N + i] = 0.1
            else:
                expected_gain = (1.0 - progress)
                if self.belief_scanned[i] > 0.5:
                    expected_gain *= 1.5
                Q[self.N + i] = expected_gain
        # Wait: small positive value (information accrues passively).
        if self.num_actions > 2 * self.N:
            Q[2 * self.N] = 0.05
        return Q

    def act(self, obs: np.ndarray) -> int:
        self._update_belief(obs)
        Q = self._action_values()
        # Boltzmann over Q for some exploration.
        temp = 0.5
        probs = np.exp(Q / temp)
        probs /= probs.sum()
        return int(self.rng.choice(self.num_actions, p=probs))

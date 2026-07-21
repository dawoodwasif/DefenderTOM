"""Level-2 attacker: maintains a model of the defender's belief.

This attacker plays best response to a defender that itself best-responds
to a belief about the attacker. It implements one level of recursion
beyond Level-1: it predicts defender actions by simulating a Level-1
defender that responds to a belief about the attacker, then chooses
its own action accordingly.
"""
from __future__ import annotations

import numpy as np

from defendertom.attackers.best_response import Level1Attacker


class Level2ToMAttacker(Level1Attacker):
    def __init__(self, env, seed: int = 0, defender_response_temp: float = 0.5, **kwargs):
        super().__init__(env, seed, **kwargs)
        self.defender_response_temp = defender_response_temp
        # Belief over what the defender thinks the attacker will do.
        self.defender_belief_about_me = np.ones(self.num_actions) / self.num_actions

    def reset(self) -> None:
        super().reset()
        self.defender_belief_about_me = np.ones(self.num_actions) / self.num_actions

    def _predicted_defender_action(self) -> np.ndarray:
        """Predict the defender's next action distribution.

        Heuristic: the defender concentrates response on targets it believes
        the attacker is most likely to attack next.
        """
        # The defender's likely action mass on each target = attacker's
        # exploit-action mass on that target.
        target_threat = np.zeros(self.N)
        for i in range(self.N):
            target_threat[i] = self.defender_belief_about_me[self.N + i]
        # Defender protects most-threatened targets first.
        protect_logits = target_threat / max(target_threat.sum(), 1e-6)
        return protect_logits

    def act(self, obs: np.ndarray) -> int:
        self._update_belief(obs)
        Q_base = self._action_values()
        # Discount exploit Q-values by predicted defender protection.
        protect_logits = self._predicted_defender_action()
        Q = Q_base.copy()
        for i in range(self.N):
            Q[self.N + i] *= (1.0 - 0.7 * protect_logits[i])
        # Update self-belief about defender belief (exponential moving avg).
        chosen_logits = np.exp(Q / self.defender_response_temp)
        chosen_logits /= chosen_logits.sum()
        self.defender_belief_about_me = 0.9 * self.defender_belief_about_me + 0.1 * chosen_logits
        # Sample.
        return int(self.rng.choice(self.num_actions, p=chosen_logits))

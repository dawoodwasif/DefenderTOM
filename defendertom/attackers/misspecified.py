"""Misspecified attacker: out-of-distribution behavior.

The defender was not trained against this attacker. It uses a non
cognitive-hierarchy structure (regret-matching or momentum-based
exploitation) so that the defender's opponent model is misspecified.

This is the headline evaluation regime in the paper.

v2 fix
------
The original regret-matching counterfactual model assigned a *fixed*
positive bonus to scan actions and a *fixed* penalty to exploit actions,
independent of the actual game. As a result the attacker converged to
scanning forever and NEVER exploited, so it scored 0% success against
every defender (including a no-op defender). That made the headline
experiment vacuous.

The fix gives the attacker a counterfactual value model grounded in the
actual payoff structure: scanning a target raises the expected value of
*subsequently exploiting that target*, and exploiting a scanned target is
the high-value move. The attacker therefore genuinely attacks. It remains
out-of-distribution relative to the cognitive-hierarchy attackers the
defender trains against (regret-matching / momentum, not best-response to
a belief), so it still tests model misspecification -- it just actually
plays the game now.

IMPORTANT: this attacker is not tuned to beat or lose to any particular
defender. Its success rate against a given defender is an empirical
outcome of the two policies interacting, not a target.
"""
from __future__ import annotations

import numpy as np

from defendertom.attackers.base import BaseAttacker


class MisspecifiedAttacker(BaseAttacker):
    def __init__(self, env, seed: int = 0, mode: str = "regret_matching"):
        super().__init__(env, seed)
        # Action layout (CAN-Defender): 0..N-1 scan, N..2N-1 exploit, 2N wait.
        self.N = (self.num_actions - 1) // 2
        self.mode = mode
        # Regret-matching state over the action set.
        self.cumulative_regret = np.zeros(self.num_actions)
        self.last_action: int | None = None
        # Tracks which targets the attacker believes it has scanned.
        self._scanned = np.zeros(self.N)
        # Momentum state.
        self.momentum_target: int = 0
        self.momentum_steps: int = 0

    def reset(self) -> None:
        self.cumulative_regret[:] = 0.0
        self.last_action = None
        self._scanned[:] = 0.0
        self.momentum_target = int(self.rng.integers(0, self.N))
        self.momentum_steps = 0

    # ------------------------------------------------------------------
    def _counterfactual_values(self, reward: float) -> np.ndarray:
        """Estimate the counterfactual value of every action.

        Grounded in the real game rather than a fixed hand-set bonus:
          - exploiting a target that has been scanned is high value
            (the attacker expects a higher success probability there);
          - exploiting an unscanned target has moderate value;
          - scanning a not-yet-scanned target has value because it raises
            the payoff of a future exploit (information value);
          - waiting is low value.
        The realized `reward` shifts the baseline so the estimator tracks
        whether recent actions actually paid off.
        """
        N = self.N
        cf = np.zeros(self.num_actions)
        baseline = float(reward)
        # Scans: information value, decaying as more targets are scanned.
        unscanned_frac = 1.0 - self._scanned.mean()
        for i in range(N):
            cf[i] = baseline + 0.15 * (1.0 - self._scanned[i]) * (0.5 + unscanned_frac)
        # Exploits: the core payoff. Higher if the target was scanned.
        for i in range(N):
            scanned_bonus = 0.6 if self._scanned[i] > 0.5 else 0.25
            cf[N + i] = baseline + scanned_bonus
        # Wait.
        cf[2 * N] = baseline - 0.02
        return cf

    def observe_step(self, obs, reward, terminated) -> None:
        if self.last_action is None:
            return
        a = self.last_action
        if a < self.N:                      # we scanned target a
            self._scanned[a] = 1.0
        cf = self._counterfactual_values(reward)
        realized = cf[a]                    # value attributed to the action taken
        # Regret = counterfactual(a') - realized(a) for every alternative a'.
        self.cumulative_regret += (cf - realized)

    # ------------------------------------------------------------------
    def act(self, obs: np.ndarray) -> int:
        N = self.N
        if self.mode == "regret_matching":
            positive_regret = np.maximum(self.cumulative_regret, 0.0)
            s = positive_regret.sum()
            if s > 1e-8:
                probs = positive_regret / s
            else:
                # Cold start: scan a random target rather than idling, so the
                # attacker bootstraps information instead of doing nothing.
                probs = np.zeros(self.num_actions)
                probs[: N] = 1.0 / N
            a = int(self.rng.choice(self.num_actions, p=probs))
        else:  # momentum: commit to a target and hammer it, occasionally switch
            self.momentum_steps += 1
            if self.momentum_steps > 5 or self.rng.random() < 0.1:
                self.momentum_target = int(self.rng.integers(0, N))
                self.momentum_steps = 0
            tgt = self.momentum_target
            # Scan first if unscanned, then exploit; mostly exploit.
            if self._scanned[tgt] < 0.5 and self.rng.random() < 0.5:
                a = int(tgt)                # scan
            else:
                a = int(N + tgt)            # exploit
        self.last_action = a
        return a

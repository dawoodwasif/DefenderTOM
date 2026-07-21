"""ICS-Grid: a SCADA / power-grid intrusion-response game (third benchmark).

This is a *distinct* simulated benchmark, complementary to CAN-Defender
(automotive bus) and the CAGE-4 enterprise surrogate. It models a supervisory
control network for an electrical substation grid:

  * ``N`` field devices (RTUs / PLCs). A subset are *critical* (they regulate
    breakers / generators); compromising enough of them trips a cascading
    blackout.
  * Compromise is **staged** (clean -> footholded -> compromised): an attacker
    needs two successful exploit steps to fully own a device, so timely
    isolation / patching can still save a footholded device.
  * The grid is **coupled**: once a critical device is fully compromised, its
    electrical neighbours become easier to exploit (cascade), modelling load
    redistribution stress.
  * The attacker wins only when ``blackout_threshold`` critical devices are
    simultaneously compromised (grid resilience), which makes the temporal
    defense problem genuinely different from CAN-Defender's single-ECU loss.

Crucially, the observation / action layout follows the shared convention used
by CAN-Defender::

    defender_obs = [ ids(N) | load(N) | decoy(N) | critical(N) | m, step, mon ]
    A_def        = [ isolate(N) | patch(N) | escalate | noop |
                     deploy-decoy(N) | false-telemetry(N) ]

so every agent (PPO, Hierarchical MARL, Hypergame, the deception baselines and
DefenderToM) and every attacker run on it unmodified, and DefenderToM's
safety-targeted, depth-timed deception mechanism applies directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from defendertom.envs.base import IRSEnv, EnvStep

CLEAN, FOOTHOLD, COMPROMISED = 0, 1, 2


@dataclass
class ICSGridConfig:
    num_nodes: int = 10
    num_critical: int = 3
    blackout_threshold: int = 2          # critical devices needed to trip blackout
    max_episode_steps: int = 200
    progress_per_step: float = 1.0 / 200.0
    # Costs.
    isolation_cost: float = 0.04
    patch_cost: float = 0.18
    decoy_cost: float = 0.02
    false_telemetry_cost: float = 0.01
    blackout_penalty: float = 1.0
    foothold_penalty: float = 0.05       # per-step drag while any critical footholded
    # Attack model (staged).
    exploit_base: float = 0.30
    exploit_with_intel: float = 0.60
    cascade_bonus: float = 0.20          # +success per fully-compromised critical neighbour
    scan_decay: float = 0.95
    # IDS.
    ids_false_positive: float = 0.05
    ids_false_negative: float = 0.25
    ids_boost_when_escalated: float = 0.5
    # Training-only dense shaping (env property; applied to every agent equally).
    reward_shaping: bool = False
    shaping_decoy_absorb: float = 0.3
    shaping_clear_critical: float = 0.3


class ICSGridEnv(IRSEnv):
    """Two-player POSG on a coupled SCADA grid (CAN-layout convention)."""

    def __init__(self, num_nodes: int = 10, num_critical: int = 3,
                 max_episode_steps: int = 200, attacker_type: int = 0, **kwargs):
        self.cfg = ICSGridConfig(num_nodes=num_nodes, num_critical=num_critical,
                                 max_episode_steps=max_episode_steps)
        if "reward_shaping" in kwargs:
            self.cfg.reward_shaping = bool(kwargs["reward_shaping"])
        if "blackout_threshold" in kwargs:
            self.cfg.blackout_threshold = int(kwargs["blackout_threshold"])
        self._attacker_type = attacker_type
        self._rng = np.random.default_rng(0)
        self.compromise: np.ndarray | None = None
        self.load: np.ndarray | None = None
        self.is_decoy: np.ndarray | None = None
        self.is_critical: np.ndarray | None = None
        self.mission_progress = 0.0
        self.step_count = 0
        self._scan_intel: np.ndarray | None = None
        self._monitoring = False

    # ----- properties (CAN-layout convention with N = num_nodes) -----
    @property
    def defender_obs_dim(self) -> int:
        return 4 * self.cfg.num_nodes + 3

    @property
    def attacker_obs_dim(self) -> int:
        return 3 * self.cfg.num_nodes + 1

    @property
    def num_defender_actions(self) -> int:
        return 4 * self.cfg.num_nodes + 2

    @property
    def num_attacker_actions(self) -> int:
        return 2 * self.cfg.num_nodes + 1

    @property
    def obs_shaping_actions(self) -> list[int]:
        N = self.cfg.num_nodes
        return list(range(2 * N + 2, 4 * N + 2))

    @property
    def attacker_type(self) -> int:
        return self._attacker_type

    # ----- core API -----
    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        N = self.cfg.num_nodes
        self.compromise = np.zeros(N, dtype=np.int32)
        self.load = self._rng.uniform(0.5, 1.5, size=N)
        self.is_decoy = np.zeros(N, dtype=bool)
        self.is_critical = np.zeros(N, dtype=bool)
        crit = self._rng.choice(N, size=self.cfg.num_critical, replace=False)
        self.is_critical[crit] = True
        self.mission_progress = 0.0
        self.step_count = 0
        self._scan_intel = np.zeros(N)
        self._monitoring = False
        return self._defender_obs(), self._attacker_obs()

    def _num_compromised_critical(self) -> int:
        return int(np.sum(self.compromise[self.is_critical] >= COMPROMISED))

    def step(self, defender_action: int, attacker_action: int) -> EnvStep:
        N = self.cfg.num_nodes
        info: dict[str, Any] = {"obs_shaping": self.is_obs_shaping(defender_action)}
        prev_comp = self.compromise.copy()
        def_cost = 0.0

        # ---- defender action ----
        if 0 <= defender_action < N:
            self.compromise[defender_action] = CLEAN
            self._scan_intel[defender_action] = 0.0
            def_cost = self.cfg.isolation_cost
        elif N <= defender_action < 2 * N:
            self.compromise[defender_action - N] = CLEAN
            def_cost = self.cfg.patch_cost
        elif defender_action == 2 * N:
            self._monitoring = True
            def_cost = 0.01
        elif defender_action == 2 * N + 1:
            def_cost = 0.0
        elif 2 * N + 2 <= defender_action < 3 * N + 2:
            i = defender_action - (2 * N + 2)
            self.is_decoy[i] = True
            def_cost = self.cfg.decoy_cost
        elif 3 * N + 2 <= defender_action < 4 * N + 2:
            def_cost = self.cfg.false_telemetry_cost
            info["false_frame_target"] = defender_action - (3 * N + 2)

        # ---- attacker action ----
        att_reward = 0.0
        att_cost = 0.0
        if 0 <= attacker_action < N:
            self._scan_intel[attacker_action] = 1.0
            att_cost = 0.01
        elif N <= attacker_action < 2 * N:
            tgt = attacker_action - N
            if self.is_decoy[tgt]:
                info["decoy_hit"] = tgt
            else:
                p = (self.cfg.exploit_with_intel if self._scan_intel[tgt] > 0.5
                     else self.cfg.exploit_base)
                # Grid coupling: nearby fully-compromised critical nodes help.
                lo, hi = max(0, tgt - 1), min(N, tgt + 2)
                neigh_comp = np.sum(self.compromise[lo:hi] >= COMPROMISED)
                p = min(0.95, p + self.cfg.cascade_bonus * float(neigh_comp))
                if self._rng.random() < p:
                    self.compromise[tgt] = min(COMPROMISED, self.compromise[tgt] + 1)
                    if self.is_critical[tgt] and self.compromise[tgt] >= COMPROMISED:
                        att_reward += self.cfg.blackout_penalty
            att_cost = 0.05
        self._scan_intel *= self.cfg.scan_decay

        # ---- progress / rewards / termination ----
        any_crit_footholded = bool(np.any(self.compromise[self.is_critical] >= FOOTHOLD))
        n_crit_comp = self._num_compromised_critical()
        blackout = n_crit_comp >= self.cfg.blackout_threshold
        progress_delta = 0.0 if any_crit_footholded else self.cfg.progress_per_step
        self.mission_progress += progress_delta

        def_reward = progress_delta - def_cost
        if any_crit_footholded:
            def_reward -= self.cfg.foothold_penalty
        if blackout:
            def_reward -= self.cfg.blackout_penalty * 0.1
        if self.cfg.reward_shaping:
            shaping = 0.0
            if "decoy_hit" in info:
                shaping += self.cfg.shaping_decoy_absorb
            cleared = (prev_comp >= FOOTHOLD) & (self.compromise < prev_comp) & self.is_critical
            if bool(cleared.any()):
                shaping += self.cfg.shaping_clear_critical * float(cleared.sum())
            def_reward += shaping
            info["shaping_bonus"] = shaping

        att_reward -= att_cost
        self.step_count += 1
        terminated = bool(self.mission_progress >= 1.0 or blackout)
        truncated = self.step_count >= self.cfg.max_episode_steps

        info["mission_progress"] = self.mission_progress
        info["any_safety_compromised"] = blackout
        info["num_decoys"] = int(self.is_decoy.sum())
        info["num_critical_compromised"] = n_crit_comp
        return EnvStep(
            defender_obs=self._defender_obs(),
            attacker_obs=self._attacker_obs(false_frame_action=defender_action),
            defender_reward=def_reward,
            attacker_reward=att_reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    # ----- observation builders (CAN layout) -----
    def _defender_obs(self) -> np.ndarray:
        N = self.cfg.num_nodes
        ids_reading = np.zeros(N)
        fn_rate = self.cfg.ids_false_negative * (
            self.cfg.ids_boost_when_escalated if self._monitoring else 1.0)
        for i in range(N):
            if self.compromise[i] > CLEAN:
                ids_reading[i] = 1.0 if self._rng.random() > fn_rate else 0.0
            else:
                ids_reading[i] = 1.0 if self._rng.random() < self.cfg.ids_false_positive else 0.0
        load_est = self.load + self._rng.normal(0, 0.05, size=N)
        obs = np.concatenate([
            ids_reading,
            load_est,
            self.is_decoy.astype(np.float32),
            self.is_critical.astype(np.float32),
            np.array([self.mission_progress,
                      self.step_count / self.cfg.max_episode_steps,
                      float(self._monitoring)]),
        ]).astype(np.float32)
        return obs

    def _attacker_obs(self, false_frame_action: int | None = None) -> np.ndarray:
        N = self.cfg.num_nodes
        banner = np.ones(N, dtype=np.float32)
        scan_result = np.where(self._scan_intel > 0.5,
                               self.compromise.astype(np.float32) / 2.0,
                               -1.0 * np.ones(N))
        load_obs = self.load + self._rng.normal(0, 0.05, size=N)
        if false_frame_action is not None and 3 * N + 2 <= false_frame_action < 4 * N + 2:
            tgt = false_frame_action - (3 * N + 2)
            load_obs[tgt] += self._rng.uniform(0.5, 1.5)
        obs = np.concatenate([
            banner, scan_result, load_obs,
            np.array([self.step_count / self.cfg.max_episode_steps]),
        ]).astype(np.float32)
        return obs

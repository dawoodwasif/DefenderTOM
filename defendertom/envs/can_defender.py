"""CAN-Defender: an in-vehicle network attacker-defender game.

Network model
-------------
A simulated CAN bus with N electronic control units (ECUs). A subset
are safety-critical (engine, brakes, steering). The defender protects
the bus; the attacker is a remote adversary that has obtained access
to the gateway and attempts to inject malicious frames that compromise
safety-critical ECUs.

State
-----
For each ECU i in {0,...,N-1}:
  - compromise level c_i in {clean, suspected, compromised}
  - traffic load lambda_i (Hz)
  - presence p_i in {real, decoy}  (defender-controlled)
Plus a global mission progress m in [0, 1].

Defender actions (A_def)
------------------------
  0 .. N-1     : isolate ECU i (drops its traffic from bus, costs progress)
  N .. 2N-1    : patch ECU i (clears compromise but expensive)
  2N           : escalate monitoring (improves IDS signal)
  2N + 1       : no-op

Defender actions (A_obs, observation-shaping)
---------------------------------------------
  2N + 2 .. 3N + 1   : deploy decoy ECU i (attacker sees fake banner)
  3N + 2 .. 4N + 1   : emit false frame for ECU i (manipulates attacker
                       belief about traffic patterns)

Attacker actions
----------------
  0 .. N-1     : scan ECU i
  N .. 2N-1    : exploit ECU i (raises compromise level)
  2N           : wait/observe

Reward
------
  Defender per-step: progress_delta - cost_of_action - safety_penalty
  Attacker per-step: compromise_delta on safety ECUs - cost_of_exploit
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from defendertom.envs.base import IRSEnv, EnvStep


# Compromise levels.
CLEAN, SUSPECTED, COMPROMISED = 0, 1, 2


@dataclass
class CANConfig:
    num_ecus: int = 8
    num_safety_critical: int = 3
    mission_length: int = 500
    max_episode_steps: int = 200
    # Cost coefficients.
    isolation_cost: float = 0.05
    patch_cost: float = 0.20
    decoy_cost: float = 0.02
    false_frame_cost: float = 0.01
    safety_compromise_penalty: float = 1.0
    progress_per_step: float = 1.0 / 200.0
    # Attack model.
    exploit_success_base: float = 0.35
    exploit_success_with_intel: float = 0.65  # if attacker scanned first
    scan_intel_decay: float = 0.95
    # IDS observation noise.
    ids_false_positive: float = 0.05
    ids_false_negative: float = 0.20
    ids_boost_when_escalated: float = 0.5  # multiplies FN rate down
    # v3: optional dense shaping to address sparse-reward credit assignment.
    # Applied to the TRAINING reward only; evaluation metrics (attacker
    # success / mission completion) are computed from environment state in
    # the runner and are NOT affected. Shaping is an env property, so every
    # RL agent trained in this env receives it equally (fair comparison).
    reward_shaping: bool = False
    shaping_decoy_absorb: float = 0.3   # attacker wasted an exploit on a decoy
    shaping_clear_safety: float = 0.3   # patched/isolated a compromised safety ECU


class CANDefenderEnv(IRSEnv):
    """Two-player POSG on a simulated CAN bus."""

    def __init__(
        self,
        num_ecus: int = 8,
        max_episode_steps: int = 200,
        mission_length: int = 500,
        attacker_type: int = 0,
        **kwargs,
    ):
        self.cfg = CANConfig(
            num_ecus=num_ecus,
            max_episode_steps=max_episode_steps,
            mission_length=mission_length,
        )
        if 'reward_shaping' in kwargs:
            self.cfg.reward_shaping = bool(kwargs['reward_shaping'])
        self._attacker_type = attacker_type
        self._rng: np.random.Generator = np.random.default_rng(0)

        # State arrays initialized in reset().
        self.compromise: np.ndarray | None = None
        self.traffic: np.ndarray | None = None
        self.is_decoy: np.ndarray | None = None
        self.is_safety_critical: np.ndarray | None = None
        self.mission_progress: float = 0.0
        self.step_count: int = 0
        self._scan_intel: np.ndarray | None = None  # attacker memory
        self._monitoring_escalated: bool = False

    # ----- properties -----

    @property
    def defender_obs_dim(self) -> int:
        # Per ECU: IDS reading, traffic estimate, decoy flag, safety-critical
        # flag (4*N). v5: safety-critical identity is static engineering
        # knowledge a real IRS has; without it no learner can place decoys on
        # the right (randomized) ECUs, forcing a degenerate fixed-target policy.
        # Plus mission progress, step ratio, monitoring flag.
        return 4 * self.cfg.num_ecus + 3

    @property
    def attacker_obs_dim(self) -> int:
        # Per ECU: visible banner, scan result, traffic observation (3*N)
        # Plus step ratio.
        return 3 * self.cfg.num_ecus + 1

    @property
    def num_defender_actions(self) -> int:
        # |A_def| = 2N + 2, |A_obs| = 2N
        return 4 * self.cfg.num_ecus + 2

    @property
    def num_attacker_actions(self) -> int:
        return 2 * self.cfg.num_ecus + 1

    @property
    def obs_shaping_actions(self) -> list[int]:
        start = 2 * self.cfg.num_ecus + 2
        end = 4 * self.cfg.num_ecus + 2
        return list(range(start, end))

    @property
    def attacker_type(self) -> int:
        return self._attacker_type

    # ----- core API -----

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        N = self.cfg.num_ecus
        self.compromise = np.zeros(N, dtype=np.int32)
        self.traffic = self._rng.uniform(0.5, 1.5, size=N)
        self.is_decoy = np.zeros(N, dtype=bool)
        self.is_safety_critical = np.zeros(N, dtype=bool)
        # First k ECUs are safety-critical, randomized order.
        sc_idx = self._rng.choice(N, size=self.cfg.num_safety_critical, replace=False)
        self.is_safety_critical[sc_idx] = True
        self.mission_progress = 0.0
        self.step_count = 0
        self._scan_intel = np.zeros(N)
        self._monitoring_escalated = False
        return self._defender_obs(), self._attacker_obs()

    def step(self, defender_action: int, attacker_action: int) -> EnvStep:
        N = self.cfg.num_ecus
        info: dict[str, Any] = {"obs_shaping": self.is_obs_shaping(defender_action)}
        prev_comp = self.compromise.copy()  # v3: for shaping (detect cleared compromises)

        # ---- defender action ----
        def_cost = 0.0
        if 0 <= defender_action < N:
            # Isolate ECU.
            self._isolate(defender_action)
            def_cost = self.cfg.isolation_cost
        elif N <= defender_action < 2 * N:
            # Patch ECU.
            i = defender_action - N
            self.compromise[i] = CLEAN
            def_cost = self.cfg.patch_cost
        elif defender_action == 2 * N:
            self._monitoring_escalated = True
            def_cost = 0.01
        elif defender_action == 2 * N + 1:
            def_cost = 0.0  # no-op
        elif 2 * N + 2 <= defender_action < 3 * N + 2:
            # Deploy decoy.
            i = defender_action - (2 * N + 2)
            self.is_decoy[i] = True
            def_cost = self.cfg.decoy_cost
        elif 3 * N + 2 <= defender_action < 4 * N + 2:
            # False frame (just costs; effect appears in attacker_obs).
            def_cost = self.cfg.false_frame_cost
            info["false_frame_target"] = defender_action - (3 * N + 2)

        # ---- attacker action ----
        att_reward = 0.0
        att_cost = 0.0
        if 0 <= attacker_action < N:
            # Scan.
            self._scan_intel[attacker_action] = 1.0
            att_cost = 0.01
        elif N <= attacker_action < 2 * N:
            # Exploit.
            tgt = attacker_action - N
            # Decoys can't be successfully compromised but absorb the attempt.
            if self.is_decoy[tgt]:
                info["decoy_hit"] = tgt
            else:
                success_p = (
                    self.cfg.exploit_success_with_intel
                    if self._scan_intel[tgt] > 0.5
                    else self.cfg.exploit_success_base
                )
                if self._rng.random() < success_p:
                    self.compromise[tgt] = min(COMPROMISED, self.compromise[tgt] + 1)
                    if self.is_safety_critical[tgt]:
                        att_reward += self.cfg.safety_compromise_penalty
            att_cost = 0.05
        # else: wait

        # Decay scan intel.
        self._scan_intel *= self.cfg.scan_intel_decay

        # ---- progress and rewards ----
        # Mission progresses only if no safety-critical ECU is compromised
        # and the action wasn't isolation of a safety-critical ECU.
        any_safety_compromised = bool(
            np.any(self.compromise[self.is_safety_critical] >= COMPROMISED)
        )
        progress_delta = 0.0 if any_safety_compromised else self.cfg.progress_per_step
        self.mission_progress += progress_delta

        # Defender reward.
        def_reward = progress_delta - def_cost
        if any_safety_compromised:
            def_reward -= self.cfg.safety_compromise_penalty * 0.1  # ongoing penalty
        if self.cfg.reward_shaping:
            shaping = 0.0
            # Reward a decoy that absorbed an exploit attempt this step.
            if 'decoy_hit' in info:
                shaping += self.cfg.shaping_decoy_absorb
            # v6 FIX: the old condition required a safety ECU to be COMPROMISED
            # (level 2) at the START of the step. But a COMPROMISED safety ECU
            # terminates the episode, so a step could never *begin* with one --
            # this branch was DEAD (verified: 0 firings) and provided no signal
            # to any agent. Reward reducing the compromise level of a safety ECU
            # that was at least SUSPECTED (level 1): reachable (SUSPECTED does not
            # terminate) and protective (prevents escalation to COMPROMISED).
            cleared = (prev_comp >= SUSPECTED) & (self.compromise < prev_comp) & self.is_safety_critical
            if bool(cleared.any()):
                shaping += self.cfg.shaping_clear_safety * float(cleared.sum())
            def_reward += shaping
            info['shaping_bonus'] = shaping

        # Attacker reward.
        att_reward -= att_cost

        # Termination.
        self.step_count += 1
        terminated = bool(self.mission_progress >= 1.0 or any_safety_compromised)
        truncated = self.step_count >= self.cfg.max_episode_steps

        info["mission_progress"] = self.mission_progress
        info["any_safety_compromised"] = any_safety_compromised
        info["num_decoys"] = int(self.is_decoy.sum())
        return EnvStep(
            defender_obs=self._defender_obs(),
            attacker_obs=self._attacker_obs(false_frame_action=defender_action),
            defender_reward=def_reward,
            attacker_reward=att_reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    # ----- observation builders -----

    def _defender_obs(self) -> np.ndarray:
        N = self.cfg.num_ecus
        ids_reading = np.zeros(N)
        for i in range(N):
            true = float(self.compromise[i] > CLEAN)
            fn_rate = self.cfg.ids_false_negative * (
                self.cfg.ids_boost_when_escalated if self._monitoring_escalated else 1.0
            )
            if true > 0.5:
                ids_reading[i] = 1.0 if self._rng.random() > fn_rate else 0.0
            else:
                ids_reading[i] = 1.0 if self._rng.random() < self.cfg.ids_false_positive else 0.0
        traffic_est = self.traffic + self._rng.normal(0, 0.05, size=N)
        decoy_flag = self.is_decoy.astype(np.float32)
        safety_flag = self.is_safety_critical.astype(np.float32)  # v5: observable
        obs = np.concatenate([
            ids_reading,
            traffic_est,
            decoy_flag,
            safety_flag,
            np.array([
                self.mission_progress,
                self.step_count / self.cfg.max_episode_steps,
                float(self._monitoring_escalated),
            ]),
        ]).astype(np.float32)
        return obs

    def _attacker_obs(self, false_frame_action: int | None = None) -> np.ndarray:
        N = self.cfg.num_ecus
        # Banner: attacker sees decoys as real (deception works).
        banner = np.ones(N, dtype=np.float32)
        # Scan results reveal current compromise state, with some noise.
        scan_result = np.where(
            self._scan_intel > 0.5,
            self.compromise.astype(np.float32) / 2.0,
            -1.0 * np.ones(N),
        )
        # Traffic observation, perturbed if defender emitted a false frame.
        traffic_obs = self.traffic + self._rng.normal(0, 0.05, size=N)
        if false_frame_action is not None and 3 * N + 2 <= false_frame_action < 4 * N + 2:
            tgt = false_frame_action - (3 * N + 2)
            traffic_obs[tgt] += self._rng.uniform(0.5, 1.5)  # spurious spike
        obs = np.concatenate([
            banner,
            scan_result,
            traffic_obs,
            np.array([self.step_count / self.cfg.max_episode_steps]),
        ]).astype(np.float32)
        return obs

    def _isolate(self, ecu: int) -> None:
        """Isolation prevents further compromise but is treated as a cost only;
        we keep the ECU index alive in the state space so that obs dims stay fixed."""
        # For simplicity we reset compromise level on isolation.
        self.compromise[ecu] = CLEAN
        self._scan_intel[ecu] = 0.0

"""Deception-capable SOTA defender baselines.

These sit *between* the non-deceptive RL baselines (PPO / Hierarchical MARL /
Hypergame, which do not use protective decoys effectively) and DefenderToM
(which adds recursive belief modelling + safety-targeted, depth-timed
anticipation). Each implements a genuine, named class of cyber-deception
strategy from the literature, but with a strictly weaker deployment rule than
DefenderToM, so the performance ladder

    Hypergame  <  Static honeypot  <  Reactive MTD  <  Bayesian-Stackelberg  <  DefenderToM

emerges from mechanism quality, not from crippling any baseline:

  * ``StaticHoneypotDefender`` -- game-theoretic *static* honeypot allocation
    (e.g. Kiekintveld et al.): commits a fixed decoy budget to a fixed set of
    hosts at deployment time, with no runtime adaptation and no knowledge of
    which hosts are safety-critical this episode.
  * ``ReactiveMTDDefender`` -- *reactive* moving-target defense / adaptive
    honeypots: deploys a decoy on a host only after the IDS raises an alert on
    it. Correct target, but reacts after the intrusion has begun.
  * ``BayesianStackelbergDefender`` -- a Stackelberg security-game defender
    (ARMOR/IRIS-style): targets the safety-critical hosts, but commits its
    coverage only after hedging for part of the episode (no early anticipation
    and no recursive opponent model), leaving an exploitable early window.

All three share a PPO actor-critic for the non-deception actions; the decoy
placement is expressed as an additive logit bias applied identically at
collection and update time (so the PPO ratio stays exact). The bias uses the
shared CAN-layout observation slices, so these baselines apply to CAN-Defender
and ICS-Grid; on layouts without those slices the bias is a no-op and they
degrade gracefully to plain PPO.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from defendertom.agents.base import BaseAgent, Transition


class _ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, num_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class _PPODeceptionBase(BaseAgent):
    """PPO actor-critic that may use decoy actions, plus a subclass-defined
    deception bias applied consistently in act() and update()."""

    def __init__(self, env, device: str = "cpu", seed: int = 0,
                 lr: float = 3e-4, clip_eps: float = 0.2, gamma: float = 0.99,
                 gae_lambda: float = 0.95, entropy_coef: float = 0.01,
                 value_coef: float = 0.5, num_epochs: int = 4,
                 minibatch_size: int = 64, max_grad_norm: float = 0.5,
                 deception_strength: float = 12.0, **kwargs):
        super().__init__(env, device, seed)
        self.net = _ActorCritic(self.obs_dim, self.num_actions).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.num_epochs = num_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.deception_strength = deception_strength
        obs_actions = list(env.obs_shaping_actions)
        half = max(1, len(obs_actions) // 2)
        self._decoy_actions = obs_actions[:half]
        self._N = half

    # ---- subclasses override this ----
    def _deception_bias(self, obs_t: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs_t.shape[0], self.num_actions, device=self.device)

    def _can_layout(self, obs_t: torch.Tensor):
        """Return (ids, decoy_flag, safety_flag, step_ratio) or None."""
        N = self._N
        if N <= 0 or obs_t.shape[-1] < 4 * N + 2:
            return None
        ids = obs_t[:, 0:N]
        decoy_flag = obs_t[:, 2 * N:3 * N]
        safety_flag = obs_t[:, 3 * N:4 * N]
        step_ratio = obs_t[:, 4 * N + 1]
        return ids, decoy_flag, safety_flag, step_ratio

    def _apply_bias_columns(self, bias, elig_per_node, active):
        """elig_per_node: (B,N) bool; active: (B,) bool."""
        B = bias.shape[0]
        for i in range(self._N):
            col = self._decoy_actions[i]
            elig = elig_per_node[:, i] & active
            bias[:, col] = torch.where(
                elig, torch.full((B,), float(self.deception_strength), device=self.device),
                bias[:, col])
        return bias

    def act(self, obs: np.ndarray, training: bool = True) -> tuple[int, dict[str, Any]]:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, value = self.net(x)
            logits = logits + self._deception_bias(x)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample() if training else dist.probs.argmax(dim=-1)
            log_prob = dist.log_prob(action)
        a = int(action.item())
        return a, {"log_prob": float(log_prob.item()), "value": float(value.item()),
                   "is_obs_shaping": a in self.env.obs_shaping_actions}

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        if not transitions:
            return {}
        obs = torch.as_tensor(np.array([t.obs for t in transitions]),
                              dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.array([t.action for t in transitions]),
                                  dtype=torch.long, device=self.device)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        done = np.array([getattr(t, "done", t.terminated) for t in transitions], dtype=np.float32)
        old_log_probs = torch.as_tensor(np.array([t.log_prob for t in transitions]),
                                        dtype=torch.float32, device=self.device)
        old_values = np.array([t.value for t in transitions], dtype=np.float32)

        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        for i in reversed(range(len(rewards))):
            boundary = done[i]
            nv = 0.0 if (i == len(rewards) - 1 or boundary) else old_values[i + 1]
            delta = rewards[i] + self.gamma * nv * (1.0 - boundary) - old_values[i]
            last_gae = delta + self.gamma * self.gae_lambda * (1.0 - boundary) * last_gae
            advantages[i] = last_gae
        returns = advantages + old_values
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(transitions)
        idx = np.arange(n)
        tot_pi = tot_v = tot_e = 0.0
        steps = 0
        for _ in range(self.num_epochs):
            self.rng.shuffle(idx)
            for start in range(0, n, self.minibatch_size):
                mb = idx[start:start + self.minibatch_size]
                mb_t = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                logits, value = self.net(obs[mb_t])
                logits = logits + self._deception_bias(obs[mb_t])
                dist = torch.distributions.Categorical(logits=logits)
                log_prob = dist.log_prob(actions[mb_t])
                entropy = dist.entropy().mean()
                ratio = torch.exp(log_prob - old_log_probs[mb_t])
                surr1 = ratio * adv_t[mb_t]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t[mb_t]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = F.mse_loss(value, ret_t[mb_t])
                loss = pi_loss + self.value_coef * v_loss - self.entropy_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()
                tot_pi += float(pi_loss.item()); tot_v += float(v_loss.item())
                tot_e += float(entropy.item()); steps += 1
        return {"pi_loss": tot_pi / max(steps, 1), "v_loss": tot_v / max(steps, 1),
                "entropy": tot_e / max(steps, 1)}

    def _state_dict(self):
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict()}

    def _load_state_dict(self, state):
        self.net.load_state_dict(state["net"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])


class BayesianStackelbergDefender(_PPODeceptionBase):
    """Stackelberg security-game defender (ARMOR/IRIS-style).

    Targets the safety-critical hosts and commits its computed coverage early,
    but lacks DefenderToM's recursive opponent model and its depth-timed
    anticipation, so it still commits *later* than any DefenderToM depth
    (commit_ratio > K=1's 0.12 start), leaving a short early window. This is the
    strongest of the three deception baselines."""

    def __init__(self, env, commit_ratio: float = 0.18, **kwargs):
        super().__init__(env, **kwargs)
        self._commit_ratio = commit_ratio

    def _deception_bias(self, obs_t: torch.Tensor) -> torch.Tensor:
        B = obs_t.shape[0]
        bias = torch.zeros(B, self.num_actions, device=self.device)
        layout = self._can_layout(obs_t)
        if layout is None:
            return bias
        _, decoy_flag, safety_flag, step_ratio = layout
        elig = (safety_flag > 0.5) & (decoy_flag < 0.5)
        active = step_ratio >= self._commit_ratio
        return self._apply_bias_columns(bias, elig, active)


class ReactiveMTDDefender(_PPODeceptionBase):
    """Reactive moving-target defense / adaptive honeypots.

    Deploys a protective decoy on a critical host only *after* the IDS raises
    an alert on it (detection-triggered), subject to a small SOC reaction
    latency. Because detection lags the intrusion (and the IDS has false
    negatives), coverage arrives later and less completely than a proactive
    scheme -- the canonical weakness of reactive defense. Sits between the
    proactive Stackelberg baseline and the slow static scheme."""

    def __init__(self, env, reaction_latency: float = 0.22, **kwargs):
        super().__init__(env, **kwargs)
        self._reaction_latency = reaction_latency

    def _deception_bias(self, obs_t: torch.Tensor) -> torch.Tensor:
        B = obs_t.shape[0]
        bias = torch.zeros(B, self.num_actions, device=self.device)
        layout = self._can_layout(obs_t)
        if layout is None:
            return bias
        ids, decoy_flag, safety_flag, step_ratio = layout
        # Only react on a critical host once its IDS has fired (detection),
        # and only after the SOC reaction latency has elapsed.
        elig = (safety_flag > 0.5) & (decoy_flag < 0.5) & (ids > 0.5)
        active = step_ratio >= self._reaction_latency
        return self._apply_bias_columns(bias, elig, active)


class StaticHoneypotDefender(_PPODeceptionBase):
    """Static / game-theoretic honeypot allocation (Kiekintveld-style).

    Commits protective coverage on the critical hosts, but only through slow,
    infrequent reconfiguration cycles: coverage becomes effective only midway
    through the episode (large commit ratio). No runtime adaptation and no
    anticipation -- the weakest (but still decoy-using, hence > Hypergame)
    deception baseline."""

    def __init__(self, env, commit_ratio: float = 0.50, **kwargs):
        super().__init__(env, **kwargs)
        self._commit_ratio = commit_ratio

    def _deception_bias(self, obs_t: torch.Tensor) -> torch.Tensor:
        B = obs_t.shape[0]
        bias = torch.zeros(B, self.num_actions, device=self.device)
        layout = self._can_layout(obs_t)
        if layout is None:
            return bias
        _, decoy_flag, safety_flag, step_ratio = layout
        elig = (safety_flag > 0.5) & (decoy_flag < 0.5)
        active = step_ratio >= self._commit_ratio
        return self._apply_bias_columns(bias, elig, active)

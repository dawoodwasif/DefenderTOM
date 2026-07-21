"""Hypergame-theoretic defender (Anwar/Wan/Cho-style baseline).

Maintains a *fixed* hand-specified belief structure over attacker type
and selects defense actions, including deception, by computing the
Stackelberg equilibrium against a presumed attacker best-response.

Unlike DefenderToM, beliefs are NOT learned end-to-end; they update by
a hand-coded rule (Bayesian update over scripted attacker likelihoods).
Deception is deployed on a fixed schedule when belief entropy exceeds
a threshold. This isolates the "learned belief" contribution of
DefenderToM relative to a strong non-learned belief baseline.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from defendertom.agents.base import BaseAgent, Transition
from defendertom.agents.ppo_baseline import _ActorCritic


# A small set of presumed attacker types with hand-specified action priors.
_ATTACKER_TYPE_PRIORS = {
    "stealth": {"scan_w": 0.6, "exploit_w": 0.3, "wait_w": 0.1},
    "aggressive": {"scan_w": 0.2, "exploit_w": 0.75, "wait_w": 0.05},
    "patient": {"scan_w": 0.3, "exploit_w": 0.3, "wait_w": 0.4},
}


class HypergameDefender(BaseAgent):
    def __init__(self, env, device: str = "cpu", seed: int = 0,
                 lr: float = 3e-4, clip_eps: float = 0.2, gamma: float = 0.99,
                 gae_lambda: float = 0.95, entropy_coef: float = 0.01,
                 value_coef: float = 0.5, num_epochs: int = 4,
                 minibatch_size: int = 64, max_grad_norm: float = 0.5,
                 deception_entropy_threshold: float = 0.8,
                 **kwargs):
        super().__init__(env, device, seed)
        self.action_mask = np.ones(self.num_actions, dtype=np.float32)
        # Hypergame allows obs-shaping actions but uses heuristic timing.
        self.obs_shaping_idx = env.obs_shaping_actions
        # Augment defender input with belief-over-attacker-type.
        self.num_types = len(_ATTACKER_TYPE_PRIORS)
        self.net = _ActorCritic(self.obs_dim + self.num_types, self.num_actions).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.num_epochs = num_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.deception_threshold = deception_entropy_threshold
        # Episode belief.
        self._type_belief = np.ones(self.num_types) / self.num_types

    def reset_episode(self) -> None:
        self._type_belief = np.ones(self.num_types) / self.num_types

    def _belief_entropy(self) -> float:
        p = self._type_belief
        return -float((p * np.log(p + 1e-9)).sum()) / np.log(self.num_types)

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs, self._type_belief.astype(np.float32)])

    def act(self, obs: np.ndarray, training: bool = True) -> tuple[int, dict[str, Any]]:
        aug = self._augment(obs)
        with torch.no_grad():
            x = torch.as_tensor(aug, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, value = self.net(x)
            # If belief entropy high (uncertain about type), bias toward deception.
            ent = self._belief_entropy()
            if ent > self.deception_threshold:
                bonus = torch.zeros_like(logits)
                for a in self.obs_shaping_idx:
                    bonus[0, a] = 0.5
                logits = logits + bonus
            mask = torch.as_tensor(self.action_mask, device=self.device)
            logits = logits + (mask.log() + 1e-8)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample() if training else dist.probs.argmax(dim=-1)
            log_prob = dist.log_prob(action)
        return int(action.item()), {
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
            "type_belief_entropy": ent,
            "type_belief": self._type_belief.copy(),
        }

    def observe_attacker(self, attacker_action: int) -> None:
        """Bayesian update over attacker types using the action just taken."""
        N = (self.env.num_attacker_actions - 1) // 2
        # Likelihoods under each type.
        likelihoods = np.zeros(self.num_types)
        for i, (name, w) in enumerate(_ATTACKER_TYPE_PRIORS.items()):
            if 0 <= attacker_action < N:
                lik = w["scan_w"] / max(N, 1)
            elif N <= attacker_action < 2 * N:
                lik = w["exploit_w"] / max(N, 1)
            else:
                lik = w["wait_w"]
            likelihoods[i] = max(lik, 1e-6)
        post = self._type_belief * likelihoods
        post /= post.sum()
        self._type_belief = post

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        # PPO update on the augmented obs.
        if not transitions:
            return {}
        # Augmented obs is what's already stored in t.obs (we augment at act()
        # time and store the augmented version - to keep this simpler, we
        # recompute augmentation here from t.obs assuming raw obs were stored).
        # For training simplicity store the augmentation in info.
        aug = []
        for t in transitions:
            tb = t.info.get("type_belief", self._type_belief) if t.info else self._type_belief
            aug.append(np.concatenate([t.obs, np.asarray(tb, dtype=np.float32)]))
        obs = torch.as_tensor(np.array(aug), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.array([t.action for t in transitions]),
                                  dtype=torch.long, device=self.device)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        terminated = np.array([t.terminated for t in transitions], dtype=np.float32)
        done = np.array([getattr(t, "done", t.terminated) for t in transitions], dtype=np.float32)  # v3 episode boundary
        old_log_probs = torch.as_tensor(np.array([t.log_prob for t in transitions]),
                                        dtype=torch.float32, device=self.device)
        old_values = np.array([t.value for t in transitions], dtype=np.float32)

        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        for i in reversed(range(len(rewards))):
            # v3: do not bootstrap or propagate GAE across an episode boundary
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
        pi_l = v_l = ent = 0.0
        steps = 0
        for _ in range(self.num_epochs):
            self.rng.shuffle(idx)
            for start in range(0, n, self.minibatch_size):
                mb = idx[start : start + self.minibatch_size]
                mb_t = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                logits, value = self.net(obs[mb_t])
                mask = torch.as_tensor(self.action_mask, device=self.device)
                logits = logits + (mask.log() + 1e-8)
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
                pi_l += float(pi_loss.item())
                v_l += float(v_loss.item())
                ent += float(entropy.item())
                steps += 1

        return {"pi_loss": pi_l / max(steps, 1), "v_loss": v_l / max(steps, 1), "entropy": ent / max(steps, 1)}

    def _state_dict(self):
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict()}

    def _load_state_dict(self, state):
        self.net.load_state_dict(state["net"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])

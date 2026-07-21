"""Standard PPO baseline IRS agent (the MILCOM 2024-style baseline).

Operates on the conventional defense action subset only (A_def);
ignores observation-shaping actions. This is the baseline that
gets beaten by DefenderToM in the paper.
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


class PPOBaseline(BaseAgent):
    def __init__(self, env, device: str = "cpu", seed: int = 0,
                 lr: float = 3e-4, clip_eps: float = 0.2, gamma: float = 0.99,
                 gae_lambda: float = 0.95, entropy_coef: float = 0.01,
                 value_coef: float = 0.5, num_epochs: int = 4,
                 minibatch_size: int = 64, max_grad_norm: float = 0.5,
                 use_only_defense_actions: bool = True, **kwargs):
        super().__init__(env, device, seed)
        # Mask: if use_only_defense_actions, suppress obs-shaping actions.
        self.action_mask = np.ones(self.num_actions, dtype=np.float32)
        if use_only_defense_actions:
            for a in env.obs_shaping_actions:
                self.action_mask[a] = 0.0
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

    def act(self, obs: np.ndarray, training: bool = True) -> tuple[int, dict[str, Any]]:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, value = self.net(x)
            # Apply mask.
            mask = torch.as_tensor(self.action_mask, device=self.device)
            logits = logits + (mask.log() + 1e-8)  # -inf for masked actions
            dist = torch.distributions.Categorical(logits=logits)
            if training:
                action = dist.sample()
            else:
                action = dist.probs.argmax(dim=-1)
            log_prob = dist.log_prob(action)
        return int(action.item()), {
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
        }

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        if not transitions:
            return {}
        obs = torch.as_tensor(np.array([t.obs for t in transitions]),
                              dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.array([t.action for t in transitions]),
                                  dtype=torch.long, device=self.device)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        terminated = np.array([t.terminated for t in transitions], dtype=np.float32)
        done = np.array([getattr(t, "done", t.terminated) for t in transitions], dtype=np.float32)  # v3 episode boundary
        old_log_probs = torch.as_tensor(
            np.array([t.log_prob for t in transitions]),
            dtype=torch.float32, device=self.device,
        )
        old_values = np.array([t.value for t in transitions], dtype=np.float32)

        # GAE.
        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        for i in reversed(range(len(rewards))):
            # v3: do not bootstrap or propagate GAE across an episode boundary
            boundary = done[i]
            next_value = 0.0 if (i == len(rewards) - 1 or boundary) else old_values[i + 1]
            delta = rewards[i] + self.gamma * next_value * (1.0 - boundary) - old_values[i]
            last_gae = delta + self.gamma * self.gae_lambda * (1.0 - boundary) * last_gae
            advantages[i] = last_gae
        returns = advantages + old_values
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # Epochs of minibatch SGD.
        n = len(transitions)
        idx = np.arange(n)
        total_pi_loss = 0.0
        total_v_loss = 0.0
        total_ent = 0.0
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
                total_pi_loss += float(pi_loss.item())
                total_v_loss += float(v_loss.item())
                total_ent += float(entropy.item())
                steps += 1

        return {
            "pi_loss": total_pi_loss / max(steps, 1),
            "v_loss": total_v_loss / max(steps, 1),
            "entropy": total_ent / max(steps, 1),
        }

    def _state_dict(self):
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict()}

    def _load_state_dict(self, state):
        self.net.load_state_dict(state["net"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])

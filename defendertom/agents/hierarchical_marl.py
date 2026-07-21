"""Hierarchical MARL baseline.

Two-level controller in the style of the AAAI 2025 CAGE-4 winners:
  - High-level "manager" picks an option (defense posture):
      0 = monitor, 1 = harden, 2 = restore, 3 = isolate-aggressive
  - Low-level "worker" picks the concrete action from A_def conditioned
    on the current option.

Both levels are PPO. The manager re-selects an option every K_h steps.
This baseline does NOT model attacker beliefs and ignores A_obs.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from defendertom.agents.base import BaseAgent, Transition


_NUM_OPTIONS = 4
_OPTION_HORIZON = 4


class _Manager(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, _NUM_OPTIONS)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class _Worker(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim + _NUM_OPTIONS, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, num_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x, option_one_hot):
        h = self.body(torch.cat([x, option_one_hot], dim=-1))
        return self.pi(h), self.v(h).squeeze(-1)


class HierarchicalMARL(BaseAgent):
    def __init__(self, env, device: str = "cpu", seed: int = 0,
                 lr: float = 3e-4, clip_eps: float = 0.2, gamma: float = 0.99,
                 gae_lambda: float = 0.95, entropy_coef: float = 0.01,
                 value_coef: float = 0.5, num_epochs: int = 4,
                 minibatch_size: int = 64, max_grad_norm: float = 0.5,
                 **kwargs):
        super().__init__(env, device, seed)
        self.action_mask = np.ones(self.num_actions, dtype=np.float32)
        for a in env.obs_shaping_actions:
            self.action_mask[a] = 0.0  # no deception
        self.manager = _Manager(self.obs_dim).to(device)
        self.worker = _Worker(self.obs_dim, self.num_actions).to(device)
        self.opt_m = torch.optim.Adam(self.manager.parameters(), lr=lr)
        self.opt_w = torch.optim.Adam(self.worker.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.num_epochs = num_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        # Episode-state.
        self._step_in_option = 0
        self._current_option = 0
        self._current_option_log_prob = 0.0
        self._current_option_value = 0.0

    def reset_episode(self) -> None:
        self._step_in_option = 0
        self._current_option = 0

    def _select_option(self, obs: torch.Tensor, training: bool):
        logits, value = self.manager(obs)
        dist = torch.distributions.Categorical(logits=logits)
        option = dist.sample() if training else dist.probs.argmax(dim=-1)
        return int(option.item()), float(dist.log_prob(option).item()), float(value.item())

    def act(self, obs: np.ndarray, training: bool = True) -> tuple[int, dict[str, Any]]:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        selected_option = False
        if self._step_in_option % _OPTION_HORIZON == 0:
            opt, opt_lp, opt_v = self._select_option(x, training)
            self._current_option = opt
            self._current_option_log_prob = opt_lp
            self._current_option_value = opt_v
            selected_option = True
        self._step_in_option += 1
        # Worker.
        with torch.no_grad():
            one_hot = F.one_hot(
                torch.tensor([self._current_option], device=self.device),
                num_classes=_NUM_OPTIONS,
            ).float()
            logits, value = self.worker(x, one_hot)
            mask = torch.as_tensor(self.action_mask, device=self.device)
            logits = logits + (mask.log() + 1e-8)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample() if training else dist.probs.argmax(dim=-1)
            log_prob = dist.log_prob(action)
        return int(action.item()), {
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
            "option": self._current_option,
            "option_log_prob": self._current_option_log_prob,
            "option_value": self._current_option_value,
            "option_selected": selected_option,
        }

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        # Update the worker similarly to flat PPO; update manager from
        # option-aligned summaries (sum of rewards over the option horizon).
        if not transitions:
            return {}
        obs = torch.as_tensor(np.array([t.obs for t in transitions]),
                              dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.array([t.action for t in transitions]),
                                  dtype=torch.long, device=self.device)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        terminated = np.array([t.terminated for t in transitions], dtype=np.float32)
        done = np.array([getattr(t, "done", t.terminated) for t in transitions], dtype=np.float32)  # v3 episode boundary
        old_log_probs = torch.as_tensor(np.array([t.log_prob for t in transitions]),
                                        dtype=torch.float32, device=self.device)
        old_values = np.array([t.value for t in transitions], dtype=np.float32)
        options = np.array([t.info.get("option", 0) if t.info else 0 for t in transitions])
        option_selected = np.array([
            bool(t.info.get("option_selected", False)) if t.info else False
            for t in transitions
        ], dtype=bool)
        option_log_probs = np.array([
            t.info.get("option_log_prob", 0.0) if t.info else 0.0
            for t in transitions
        ], dtype=np.float32)
        option_values = np.array([
            t.info.get("option_value", 0.0) if t.info else 0.0
            for t in transitions
        ], dtype=np.float32)

        # GAE on worker stream.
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
        opt_t = torch.as_tensor(options, dtype=torch.long, device=self.device)

        manager_indices = np.flatnonzero(option_selected)
        if len(manager_indices) > 0:
            manager_returns = np.zeros(len(transitions), dtype=np.float32)
            for i in manager_indices:
                discounted = 0.0
                discount = 1.0
                for j in range(i, min(i + _OPTION_HORIZON, len(rewards))):
                    discounted += discount * rewards[j]
                    if done[j]:
                        break
                    discount *= self.gamma
                manager_returns[i] = discounted
            manager_adv = manager_returns[manager_indices] - option_values[manager_indices]
            manager_adv_t = torch.as_tensor(manager_adv, dtype=torch.float32, device=self.device)
            manager_adv_t = (manager_adv_t - manager_adv_t.mean()) / (manager_adv_t.std() + 1e-8)
            manager_ret_t = torch.as_tensor(manager_returns[manager_indices], dtype=torch.float32, device=self.device)
            manager_old_log_probs_t = torch.as_tensor(option_log_probs[manager_indices],
                                                      dtype=torch.float32, device=self.device)
            manager_obs_t = obs[torch.as_tensor(manager_indices, dtype=torch.long, device=self.device)]
            manager_opt_t = opt_t[torch.as_tensor(manager_indices, dtype=torch.long, device=self.device)]
        else:
            manager_adv_t = torch.empty(0, dtype=torch.float32, device=self.device)
            manager_ret_t = torch.empty(0, dtype=torch.float32, device=self.device)
            manager_old_log_probs_t = torch.empty(0, dtype=torch.float32, device=self.device)
            manager_obs_t = torch.empty((0, obs.shape[-1]), dtype=torch.float32, device=self.device)
            manager_opt_t = torch.empty(0, dtype=torch.long, device=self.device)

        n = len(transitions)
        idx = np.arange(n)
        worker_pi = worker_v = ent = 0.0
        manager_pi = manager_v = manager_ent = 0.0
        steps = 0
        for _ in range(self.num_epochs):
            self.rng.shuffle(idx)
            for start in range(0, n, self.minibatch_size):
                mb = idx[start : start + self.minibatch_size]
                mb_t = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                one_hot = F.one_hot(opt_t[mb_t], num_classes=_NUM_OPTIONS).float()
                logits, value = self.worker(obs[mb_t], one_hot)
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
                self.opt_w.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.worker.parameters(), self.max_grad_norm)
                self.opt_w.step()
                worker_pi += float(pi_loss.item())
                worker_v += float(v_loss.item())
                ent += float(entropy.item())
                steps += 1

            if len(manager_indices) > 0:
                manager_idx = np.arange(len(manager_indices))
                self.rng.shuffle(manager_idx)
                for start in range(0, len(manager_indices), self.minibatch_size):
                    mb = manager_idx[start : start + self.minibatch_size]
                    mb_t = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                    logits, value = self.manager(manager_obs_t[mb_t])
                    dist = torch.distributions.Categorical(logits=logits)
                    log_prob = dist.log_prob(manager_opt_t[mb_t])
                    entropy = dist.entropy().mean()
                    ratio = torch.exp(log_prob - manager_old_log_probs_t[mb_t])
                    surr1 = ratio * manager_adv_t[mb_t]
                    surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * manager_adv_t[mb_t]
                    m_pi_loss = -torch.min(surr1, surr2).mean()
                    m_v_loss = F.mse_loss(value, manager_ret_t[mb_t])
                    m_loss = m_pi_loss + self.value_coef * m_v_loss - self.entropy_coef * entropy
                    self.opt_m.zero_grad()
                    m_loss.backward()
                    nn.utils.clip_grad_norm_(self.manager.parameters(), self.max_grad_norm)
                    self.opt_m.step()
                    manager_pi += float(m_pi_loss.item())
                    manager_v += float(m_v_loss.item())
                    manager_ent += float(entropy.item())

        return {
            "worker_pi": worker_pi / max(steps, 1),
            "worker_v": worker_v / max(steps, 1),
            "entropy": ent / max(steps, 1),
            "manager_pi": manager_pi / max(len(manager_indices), 1),
            "manager_v": manager_v / max(len(manager_indices), 1),
            "manager_entropy": manager_ent / max(len(manager_indices), 1),
            "manager_loss": (manager_pi + self.value_coef * manager_v - self.entropy_coef * manager_ent) / max(len(manager_indices), 1),
        }

    def _state_dict(self):
        return {
            "manager": self.manager.state_dict(),
            "worker": self.worker.state_dict(),
            "opt_m": self.opt_m.state_dict(),
            "opt_w": self.opt_w.state_dict(),
        }

    def _load_state_dict(self, state):
        self.manager.load_state_dict(state["manager"])
        self.worker.load_state_dict(state["worker"])
        if "opt_m" in state:
            self.opt_m.load_state_dict(state["opt_m"])
            self.opt_w.load_state_dict(state["opt_w"])

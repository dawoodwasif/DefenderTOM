"""Black-box PPO attacker: learned policy, no explicit defender model."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from defendertom.attackers.base import BaseAttacker


class _PolicyNet(nn.Module):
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


class BlackBoxPPOAttacker(BaseAttacker):
    """Wraps a trained policy network.

    If no checkpoint is supplied, behaves stochastically with a soft
    heuristic prior (so it's usable in evaluation before being trained).
    """

    def __init__(self, env, seed: int = 0, ckpt_path: str | None = None,
                 device: str = "cpu", temperature: float = 1.0):
        super().__init__(env, seed)
        self.device = device
        self.temperature = temperature
        self.policy = _PolicyNet(self.obs_dim, self.num_actions).to(device)
        self.policy.eval()
        if ckpt_path is not None:
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            self.policy.load_state_dict(state)
            self.has_weights = True
        else:
            self.has_weights = False

    def act(self, obs: np.ndarray) -> int:
        if not self.has_weights:
            # Fallback heuristic to exercise the env.
            N = (self.num_actions - 1) // 2
            if self.rng.random() < 0.4:
                return int(self.rng.integers(0, N))  # scan
            elif self.rng.random() < 0.85:
                return int(N + self.rng.integers(0, N))  # exploit
            else:
                return self.num_actions - 1  # wait
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, _ = self.policy(x)
            probs = torch.softmax(logits / self.temperature, dim=-1).squeeze(0).cpu().numpy()
        return int(self.rng.choice(self.num_actions, p=probs))

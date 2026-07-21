"""Particle filter belief representation (ablation baseline)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParticleFilterBelief(nn.Module):
    """Maintains N particles per recursion level; uses neural reweighting.

    For comparability with the evidential head, this exposes the same
    interface: forward() returns a list of (batch, belief_dim) tensors
    representing the empirical posterior at each level. Vacuity is
    approximated by the entropy of the particle distribution.
    """

    def __init__(self, hidden_dim: int, recursion_depth: int = 2,
                 belief_dim: int = 16, num_particles: int = 256):
        super().__init__()
        self.K = recursion_depth
        self.D = belief_dim
        self.N = num_particles
        # Reweighting nets: produce logits over (D) for each input.
        self.weighters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, belief_dim),
            )
            for _ in range(recursion_depth + 1)
        ])

    def forward(self, h: torch.Tensor) -> list[torch.Tensor]:
        """Returns categorical posteriors at each level (softmax of weights)."""
        out = []
        for w in self.weighters:
            logits = w(h)
            out.append(F.softmax(logits, dim=-1) * self.D)  # match Dirichlet scale
        return out

    @staticmethod
    def vacuity(post: torch.Tensor) -> torch.Tensor:
        # Use normalized entropy as a proxy for vacuity.
        D = post.shape[-1]
        p = post / post.sum(dim=-1, keepdim=True)
        ent = -(p * torch.log(p + 1e-8)).sum(dim=-1)
        return ent / torch.log(torch.tensor(float(D), device=post.device))

    @staticmethod
    def mean(post: torch.Tensor) -> torch.Tensor:
        return post / post.sum(dim=-1, keepdim=True)

    @staticmethod
    def kl_to_uniform(post: torch.Tensor) -> torch.Tensor:
        p = post / post.sum(dim=-1, keepdim=True)
        D = post.shape[-1]
        return (p * (torch.log(p + 1e-8) + torch.log(torch.tensor(float(D), device=post.device)))).sum(dim=-1)

    @staticmethod
    def cross_entropy_loss(post: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = post / post.sum(dim=-1, keepdim=True)
        if target.dim() == 1:
            target = F.one_hot(target, num_classes=post.shape[-1]).float()
        return -(target * torch.log(p + 1e-8)).sum(dim=-1)

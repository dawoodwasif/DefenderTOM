"""Latent belief baseline (ablation): a learned embedding with no
explicit uncertainty representation. This is what a 'standard' deep
RL agent that does opponent modeling without ToM would use.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LatentBeliefHead(nn.Module):
    def __init__(self, hidden_dim: int, recursion_depth: int = 2, belief_dim: int = 16):
        super().__init__()
        self.K = recursion_depth
        self.D = belief_dim
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, belief_dim),
            )
            for _ in range(recursion_depth + 1)
        ])

    def forward(self, h: torch.Tensor) -> list[torch.Tensor]:
        # Returns raw embeddings; the policy must learn to use them.
        return [head(h) for head in self.heads]

    @staticmethod
    def vacuity(emb: torch.Tensor) -> torch.Tensor:
        # No closed-form vacuity; use the norm as a (poor) proxy.
        return 1.0 / (1.0 + emb.norm(dim=-1))

    @staticmethod
    def mean(emb: torch.Tensor) -> torch.Tensor:
        return torch.softmax(emb, dim=-1)

    @staticmethod
    def kl_to_uniform(emb: torch.Tensor) -> torch.Tensor:
        p = torch.softmax(emb, dim=-1)
        D = emb.shape[-1]
        return (p * (torch.log(p + 1e-8) + torch.log(torch.tensor(float(D), device=emb.device)))).sum(dim=-1)

    @staticmethod
    def cross_entropy_loss(emb: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        if target.dim() == 1:
            return F.cross_entropy(emb, target, reduction="none")
        log_p = torch.log_softmax(emb, dim=-1)
        return -(target * log_p).sum(dim=-1)

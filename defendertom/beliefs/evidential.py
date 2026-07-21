"""Evidential belief head with Dirichlet posteriors over recursive beliefs.

Outputs concentration parameters alpha for each recursion level k = 0..K.
Vacuity (uncertainty) is computed in closed form as K_dim / sum(alpha).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialBeliefHead(nn.Module):
    """Maps an encoded history to Dirichlet parameters at each recursion level.

    Parameters
    ----------
    hidden_dim : int
        Width of the input feature.
    recursion_depth : int
        K in the paper (number of recursion levels).
    belief_dim : int
        Dimensionality of each level's Dirichlet (categorical support size).
    """

    def __init__(self, hidden_dim: int, recursion_depth: int = 2, belief_dim: int = 16):
        super().__init__()
        self.K = recursion_depth
        self.D = belief_dim
        # One head per recursion level; each outputs D positive evidence values.
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, belief_dim),
            )
            for _ in range(recursion_depth + 1)
        ])

    def forward(self, h: torch.Tensor) -> list[torch.Tensor]:
        """Returns list of alphas, one per recursion level.

        Uses softplus to ensure positivity, plus 1 so concentration >= 1.
        Each alpha has shape (batch, belief_dim).
        """
        return [F.softplus(head(h)) + 1.0 for head in self.heads]

    @staticmethod
    def vacuity(alpha: torch.Tensor) -> torch.Tensor:
        """Closed-form vacuity (uncertainty mass).

        v = D / sum(alpha).
        Shape: (batch,).
        """
        D = alpha.shape[-1]
        return D / alpha.sum(dim=-1)

    @staticmethod
    def mean(alpha: torch.Tensor) -> torch.Tensor:
        """Dirichlet mean: alpha / sum(alpha)."""
        return alpha / alpha.sum(dim=-1, keepdim=True)

    @staticmethod
    def kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
        """KL(Dir(alpha) || Dir(1)). Regularizer that pulls toward uniform
        when there's no evidence. Used as the evidential loss term."""
        D = alpha.shape[-1]
        alpha0 = alpha.sum(dim=-1, keepdim=True)
        # log Gamma terms.
        lg_alpha0 = torch.lgamma(alpha0).squeeze(-1)
        lg_alpha = torch.lgamma(alpha).sum(dim=-1)
        lg_D = torch.lgamma(torch.tensor(float(D), device=alpha.device))
        digamma_term = ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(alpha0))).sum(dim=-1)
        return lg_alpha0 - lg_alpha - lg_D + digamma_term

    @staticmethod
    def cross_entropy_loss(alpha: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Expected cross-entropy under the Dirichlet posterior.

        target: integer class labels (batch,) or one-hot (batch, D).
        """
        if target.dim() == 1:
            target = F.one_hot(target, num_classes=alpha.shape[-1]).float()
        alpha0 = alpha.sum(dim=-1, keepdim=True)
        return (target * (torch.digamma(alpha0) - torch.digamma(alpha))).sum(dim=-1)

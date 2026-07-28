"""Belief-driven deception gating and targeting for DefenderToM.

This module implements the deception mechanism exactly as specified in
Section 4.4 of the paper, with no schedule, no episode-step trigger, and no
reads of ground-truth environment flags.

Design invariants (each one is a property the paper claims and this module
enforces structurally, so that a reviewer can verify the claim by reading the
code rather than by trusting the text):

  I1. Recursion depth K influences behaviour ONLY through the belief
      hierarchy. There is no term anywhere in this file that reads K and
      converts it into a timing offset, a bias magnitude, or a schedule.
      If deeper K acts earlier, that is because deeper belief heads reach
      low level-1 vacuity sooner -- an empirical outcome, not a construction.

  II2. The deception gate is a function of the belief head output alone:
      the level-1 vacuity v^1 and the divergence D_KL(b^1_D || b^tgt).
      It does not observe the episode step ratio.

  I3. Targeting is belief-guided. Each observation-shaping action is scored
      by the reduction in divergence to the target belief that the learned
      shaping model predicts it will induce. No safety-critical flags, decoy
      occupancy bits, or other privileged state slices are read.

  I4. The thresholds tau_v and tau_d are nn.Parameters, optimised jointly
      with the policy through the temperature-controlled sigmoid relaxation
      described in Section 4.4 -- not constants set by hand.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShapingModel(nn.Module):
    """Predicts how each observation-shaping action moves the attacker's belief.

    This is the learned stand-in for O_A(. | s, a) referenced in Section 3.3.
    For each shaping action a in A_obs it emits a logit-space displacement
    applied to the defender's current estimate of the attacker's belief b^1_D.

    Learning this displacement is what makes targeting *belief-guided*: the
    agent must discover which shaping action moves the adversary toward b^tgt,
    rather than being told which hosts matter.
    """

    def __init__(self, belief_dim: int, num_obs_actions: int, hidden: int = 64):
        super().__init__()
        self.num_obs_actions = num_obs_actions
        self.belief_dim = belief_dim
        self.net = nn.Sequential(
            nn.Linear(belief_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_obs_actions * belief_dim),
        )

    def forward(self, b1: torch.Tensor) -> torch.Tensor:
        """b1: (B, belief_dim) -> (B, num_obs_actions, belief_dim) predicted posteriors."""
        B = b1.shape[0]
        delta = self.net(b1).view(B, self.num_obs_actions, self.belief_dim)
        base = torch.log(b1.clamp_min(1e-8)).unsqueeze(1)
        return F.softmax(base + delta, dim=-1)


class BeliefDeceptionController(nn.Module):
    """Gate + targeting, both driven purely by the recursive belief state.

    Replaces `_anticipation_start_ratio` and `_deception_bias` in
    defender_tom.py. Those two methods, the `anticipation_unit` /
    `anticipation_k_ref` constructor arguments, and the `_bootstrap_actions`
    machinery should all be deleted when this is wired in.
    """

    def __init__(self, belief_dim: int, num_actions: int, obs_action_idx: list[int],
                 tau_v_init: float = 0.15, tau_d_init: float = 0.25,
                 temperature: float = 0.05, max_bias: float = 4.0):
        super().__init__()
        self.obs_action_idx = list(obs_action_idx)
        self.num_actions = num_actions
        self.belief_dim = belief_dim

        # I4: learnable thresholds, in unconstrained space so optimisation is
        # stable; sigmoid maps them back into [0, 1] where vacuity lives.
        self._tau_v_raw = nn.Parameter(torch.logit(torch.tensor(tau_v_init)))
        self._tau_d_raw = nn.Parameter(torch.tensor(float(tau_d_init)).log())
        self.temperature = temperature

        # Bounded so the bias cannot swamp the policy logits. The v7 value of
        # 12.0 was large enough to make the argmax deterministic regardless of
        # what the policy had learned; that is a scripted policy wearing a
        # learned policy's clothes. Keep this small and let training use it.
        self.max_bias = max_bias

        self.shaping = ShapingModel(belief_dim, len(obs_action_idx))

    @property
    def tau_v(self) -> torch.Tensor:
        return torch.sigmoid(self._tau_v_raw)

    @property
    def tau_d(self) -> torch.Tensor:
        return self._tau_d_raw.exp()

    @staticmethod
    def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        p = p.clamp_min(1e-8)
        q = q.clamp_min(1e-8)
        return (p * (p.log() - q.log())).sum(-1)

    def gate(self, vacuity1: torch.Tensor, kl_to_target: torch.Tensor) -> torch.Tensor:
        """Soft realisation of the Section 4.4 rule: v^1 < tau_v AND KL > tau_d.

        I2: depends on the belief state only. Note the absence of any step or
        episode-fraction argument -- there is nowhere for a schedule to enter.
        """
        confident = torch.sigmoid((self.tau_v - vacuity1) / self.temperature)
        exploitable = torch.sigmoid((kl_to_target - self.tau_d) / self.temperature)
        return confident * exploitable

    def forward(self, b1: torch.Tensor, vacuity1: torch.Tensor,
                b_target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return an additive logit bias over the full action space.

        b1:        (B, belief_dim) defender's estimate of the attacker's belief
        vacuity1:  (B,)            level-1 Dirichlet vacuity
        b_target:  (B, belief_dim) target belief b^tgt
        """
        B = b1.shape[0]
        device = b1.device

        kl_now = self._kl(b1, b_target)                       # (B,)
        g = self.gate(vacuity1, kl_now)                       # (B,)

        # I3: score each shaping action by predicted divergence reduction.
        b_post = self.shaping(b1)                             # (B, n_obs, dim)
        kl_post = self._kl(b_post, b_target.unsqueeze(1))     # (B, n_obs)
        gain = (kl_now.unsqueeze(1) - kl_post).clamp_min(0.0)

        # Normalise across shaping actions so the *relative* preference is
        # belief-driven and the *magnitude* is gated. A uniform gain profile
        # yields a uniform bias, i.e. no targeting -- which is the correct
        # degenerate behaviour when beliefs carry no information.
        weights = torch.softmax(gain / max(self.temperature, 1e-6), dim=-1)

        bias = torch.zeros(B, self.num_actions, device=device)
        scaled = self.max_bias * g.unsqueeze(1) * weights     # (B, n_obs)
        for j, col in enumerate(self.obs_action_idx):
            bias[:, col] = scaled[:, j]

        diagnostics = {
            "gate": g.detach(),
            "kl_to_target": kl_now.detach(),
            "vacuity1": vacuity1.detach(),
            "tau_v": self.tau_v.detach(),
            "tau_d": self.tau_d.detach(),
            "shaping_entropy": -(weights * weights.clamp_min(1e-8).log()).sum(-1).detach(),
        }
        return bias, diagnostics

    def shaping_model_loss(self, b1_prev: torch.Tensor, action_j: torch.Tensor,
                           b1_next: torch.Tensor) -> torch.Tensor:
        """Supervises ShapingModel against realised belief transitions.

        Call this from the PPO update with transitions where a shaping action
        was taken. Without it the shaping model is unconstrained and the
        'targeting' is arbitrary rather than belief-guided.
        """
        pred = self.shaping(b1_prev)                                   # (B, n_obs, dim)
        pred = pred.gather(
            1, action_j.view(-1, 1, 1).expand(-1, 1, self.belief_dim)
        ).squeeze(1)
        return self._kl(b1_next.detach(), pred).mean()

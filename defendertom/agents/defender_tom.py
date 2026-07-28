"""DefenderToM: the main method.

Combines:
  - GRU encoder over defender history
  - Evidential belief head: Dirichlet posteriors over recursive beliefs
    b^0, b^1, ..., b^K
  - PPO policy head
  - Learned deception-timing rule based on vacuity + KL to target belief
  - KL-regularized objective driving attacker beliefs toward b^{1,target}
"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from defendertom.agents.base import BaseAgent, Transition
from defendertom.agents.deception import BeliefDeceptionController
from defendertom.beliefs import EvidentialBeliefHead, ParticleFilterBelief, LatentBeliefHead


_BELIEF_HEADS = {
    "evidential": EvidentialBeliefHead,
    "particle": ParticleFilterBelief,
    "latent": LatentBeliefHead,
}


class _Encoder(nn.Module):
    """Shared recurrent encoder over (obs, prev_action) history."""

    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.embed = nn.Linear(obs_dim + num_actions, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.hidden_dim = hidden

    def initial_state(self, batch: int = 1, device: str = "cpu") -> torch.Tensor:
        return torch.zeros(batch, self.hidden_dim, device=device)

    def forward(self, obs: torch.Tensor, prev_action_oh: torch.Tensor,
                h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tanh(self.embed(torch.cat([obs, prev_action_oh], dim=-1)))
        h_new = self.gru(x, h)
        return h_new, h_new


class _PolicyHead(nn.Module):
    def __init__(self, hidden: int, num_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, num_actions),
        )
        self.v = nn.Linear(hidden, 1)

    def forward(self, h):
        return self.net(h), self.v(h).squeeze(-1)


class DefenderToM(BaseAgent):
    def __init__(self, env, device: str = "cpu", seed: int = 0,
                 lr: float = 3e-4, clip_eps: float = 0.2, gamma: float = 0.99,
                 gae_lambda: float = 0.95, entropy_coef: float = 0.01,
                 value_coef: float = 0.5, num_epochs: int = 4,
                 minibatch_size: int = 64, max_grad_norm: float = 0.5,
                 recursion_depth: int = 2, belief_dim: int = 16,
                 kl_weight: float = 0.1, vacuity_threshold: float = 0.3,
                 kl_threshold: float = 0.5, evidential_coef: float = 0.05,
                 belief_head: str = "evidential",
                 target_belief_mode: str = "learned",
                 hidden_dim: int = 128,
                 # Bounded so the additive bias cannot decide the argmax on its
                 # own. At large values (the old default was 12.0) the greedy
                 # action is fixed by the bias whatever the policy learned,
                 # which makes the "learned policy" a constant in disguise.
                 max_deception_bias: float = 4.0,
                 gate_temperature: float = 0.05,
                 # Weight on the supervised loss that fits the shaping model to
                 # realised belief transitions. Without it the shaping model is
                 # unconstrained and targeting is arbitrary rather than
                 # belief-guided.
                 shaping_coef: float = 0.1,
                 **kwargs):
        super().__init__(env, device, seed)
        self.K = recursion_depth
        self.belief_dim = belief_dim
        self.kl_weight = kl_weight
        self.evidential_coef = evidential_coef
        self.shaping_coef = shaping_coef
        self.target_belief_mode = target_belief_mode

        # Ablation knob (inference-time), implemented without privileged state:
        #   "targeted"   -> belief-guided weighting over shaping actions
        #   "untargeted" -> same gate and magnitude, uniform over shaping
        #                   actions (lesions targeting, preserves dosage)
        #   "off"        -> no deception bias (policy-only lesion)
        # Setting this on a loaded checkpoint lets the component ablation reuse
        # a single trained model.
        self.deception_mode = "targeted"

        # Networks.
        self.encoder = _Encoder(self.obs_dim, self.num_actions, hidden=hidden_dim).to(device)
        bh_cls = _BELIEF_HEADS[belief_head]
        self.belief_head = bh_cls(hidden_dim, recursion_depth, belief_dim).to(device)
        self.belief_head_name = belief_head
        self.policy_head = _PolicyHead(hidden_dim + (recursion_depth + 1) * belief_dim,
                                       self.num_actions).to(device)

        # The controller ranges over the WHOLE shaping action set. Earlier code
        # restricted the bias to the decoy half on the grounds that only decoys
        # absorb exploits -- but that is exactly the kind of thing the shaping
        # model is supposed to discover from belief transitions. Handing it over
        # as a prior is what made the mechanism look belief-driven when it was
        # not.
        self._obs_actions = list(self.env.obs_shaping_actions)
        self.deception = BeliefDeceptionController(
            belief_dim=belief_dim,
            num_actions=self.num_actions,
            obs_action_idx=self._obs_actions,
            tau_v_init=vacuity_threshold,
            tau_d_init=kl_threshold,
            temperature=gate_temperature,
            max_bias=max_deception_bias,
        ).to(device)

        self.opt = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.belief_head.parameters())
            + list(self.policy_head.parameters())
            + list(self.deception.parameters()),
            lr=lr,
        )

        self.clip_eps = clip_eps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.num_epochs = num_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm

        # Target attacker belief (b^{1, target}) for the KL regularizer.
        if target_belief_mode == "fixed":
            tgt = np.ones(belief_dim) * 0.5
            tgt[-1] = 5.0
            self._target_b1 = torch.tensor(tgt, dtype=torch.float32, device=device)
        else:
            self._target_b1 = nn.Parameter(
                torch.ones(belief_dim, device=device), requires_grad=True
            )
            self.opt.add_param_group({"params": [self._target_b1]})

        # Episode state.
        self._hidden: torch.Tensor | None = None
        self._prev_action: int = 0
        self._episode_t: int = 0

    # ---- runtime helpers ----

    def reset_episode(self) -> None:
        self._hidden = self.encoder.initial_state(1, self.device)
        # -1 is a sentinel meaning "no previous action", encoded as an all-zeros
        # vector to match the all-zeros `prev` used in update()'s re-roll.
        self._prev_action = -1
        self._episode_t = 0

    def _featurize(self, obs: np.ndarray) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self._hidden is None:
            self.reset_episode()
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self._prev_action < 0:
            prev_oh = torch.zeros(1, self.num_actions, device=self.device)
        else:
            prev_oh = F.one_hot(
                torch.tensor([self._prev_action], device=self.device),
                num_classes=self.num_actions,
            ).float()
        h, self._hidden = self.encoder(x, prev_oh, self._hidden)
        alphas = self.belief_head(h)
        belief_feats = torch.cat([self.belief_head.mean(a) for a in alphas], dim=-1)
        feat = torch.cat([h, belief_feats], dim=-1)
        return feat, alphas

    def _normalized_target(self) -> torch.Tensor:
        tgt = self._target_b1
        return tgt / tgt.sum()

    def _deception_bias(self, alphas: list[torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """Additive logit bias over the action space, driven by beliefs alone.

        Takes no observation and no episode step. There is deliberately no
        parameter through which a schedule or a privileged state slice could
        be supplied.
        """
        B = alphas[0].shape[0]
        zero = torch.zeros(B, self.num_actions, device=self.device)

        if self.deception_mode == "off" or len(alphas) < 2:
            # K=0 has no level-1 belief, so there is nothing to aim at and the
            # gate stays shut. That is the intended behaviour, not a guard.
            return zero, {}

        b1 = self.belief_head.mean(alphas[1])
        vac1 = self.belief_head.vacuity(alphas[1]).view(B)
        tgt = self._normalized_target().unsqueeze(0).expand(B, -1)

        bias, diag = self.deception(b1, vac1, tgt)

        if self.deception_mode == "untargeted":
            # Same gate, same total dosage, uniform across shaping actions.
            total = bias[:, self._obs_actions].sum(dim=-1, keepdim=True)
            share = total / max(len(self._obs_actions), 1)
            bias = torch.zeros_like(bias)
            bias[:, self._obs_actions] = share
        return bias, diag

    # ---- API ----

    def act(self, obs: np.ndarray, training: bool = True) -> tuple[int, dict[str, Any]]:
        with torch.no_grad():
            feat, alphas = self._featurize(obs)
            logits, value = self.policy_head(feat)
            bias, diag = self._deception_bias(alphas)
            logits = logits + bias
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample() if training else dist.probs.argmax(dim=-1)
            log_prob = dist.log_prob(action)

            v1 = float(self.belief_head.vacuity(alphas[1]).item()) if len(alphas) > 1 else 0.0
            gate = float(diag["gate"].item()) if "gate" in diag else 0.0

        a = int(action.item())
        self._prev_action = a
        self._episode_t += 1
        return a, {
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
            "vacuity_b1": v1,
            "deception_gate": gate,
            "alpha_snapshot": [x.detach().cpu().numpy() for x in alphas],
            "is_obs_shaping": a in self.env.obs_shaping_actions,
        }

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        if not transitions:
            return {}
        T = len(transitions)
        obs = torch.as_tensor(np.array([t.obs for t in transitions]),
                              dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.array([t.action for t in transitions]),
                                  dtype=torch.long, device=self.device)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        done = np.array([getattr(t, "done", t.terminated) for t in transitions],
                        dtype=np.float32)
        old_log_probs = torch.as_tensor(np.array([t.log_prob for t in transitions]),
                                        dtype=torch.float32, device=self.device)
        old_values = np.array([t.value for t in transitions], dtype=np.float32)

        # GAE, cut at episode boundaries.
        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        for i in reversed(range(T)):
            boundary = done[i]
            nv = 0.0 if (i == T - 1 or boundary) else old_values[i + 1]
            delta = rewards[i] + self.gamma * nv * (1.0 - boundary) - old_values[i]
            last_gae = delta + self.gamma * self.gae_lambda * (1.0 - boundary) * last_gae
            advantages[i] = last_gae
        returns = advantages + old_values
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # Which timesteps took a shaping action, for the shaping-model loss.
        obs_action_pos = {a: j for j, a in enumerate(self._obs_actions)}
        shaping_t = [t for t in range(T) if int(actions[t].item()) in obs_action_pos]

        pi_l = v_l = ent = kl_l = ev_l = sh_l = 0.0
        steps = 0

        for _ in range(self.num_epochs):
            # Re-roll the recurrent encoder, resetting at episode boundaries so
            # recomputed log-probs match those used at collection time.
            h = self.encoder.initial_state(1, self.device)
            feats, all_alphas = [], []
            prev = torch.zeros(1, self.num_actions, device=self.device)
            for t in range(T):
                if t > 0 and done[t - 1]:
                    h = self.encoder.initial_state(1, self.device)
                    prev = torch.zeros(1, self.num_actions, device=self.device)
                h, _ = self.encoder(obs[t : t + 1], prev, h)
                alphas = self.belief_head(h)
                belief_feats = torch.cat([self.belief_head.mean(a) for a in alphas], dim=-1)
                feats.append(torch.cat([h, belief_feats], dim=-1))
                all_alphas.append(alphas)
                prev = F.one_hot(actions[t : t + 1], num_classes=self.num_actions).float()

            feats_t = torch.cat(feats, dim=0)
            logits, values = self.policy_head(feats_t)

            bias = torch.zeros_like(logits)
            for t, alphas in enumerate(all_alphas):
                b, _ = self._deception_bias(alphas)
                bias[t : t + 1] = b
            logits = logits + bias

            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            ratio = torch.exp(log_prob - old_log_probs)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t
            pi_loss = -torch.min(surr1, surr2).mean()
            v_loss = F.mse_loss(values, ret_t)

            # KL regularizer toward the target attacker belief (level-1 only).
            kl_terms = []
            for alphas in all_alphas:
                if len(alphas) > 1:
                    p = self.belief_head.mean(alphas[1])
                    tgt = self._normalized_target().unsqueeze(0)
                    kl_terms.append((p * (torch.log(p + 1e-8) - torch.log(tgt + 1e-8))).sum(dim=-1))
            kl_term = (torch.stack(kl_terms).mean() if kl_terms
                       else torch.tensor(0.0, device=self.device))

            # Evidential regularizer: KL(Dir(alpha) || Dir(1)).
            ev_terms = [self.belief_head.kl_to_uniform(a)
                        for alphas in all_alphas for a in alphas]
            ev_term = (torch.cat(ev_terms).mean() if ev_terms
                       else torch.tensor(0.0, device=self.device))

            # Shaping model: fit predicted post-action belief to the realised
            # next-step level-1 belief. This is what makes targeting learned.
            sh_term = torch.tensor(0.0, device=self.device)
            usable = [t for t in shaping_t if t + 1 < T and not done[t] and len(all_alphas[t]) > 1]
            if usable:
                b_prev = torch.cat([self.belief_head.mean(all_alphas[t][1]) for t in usable], dim=0)
                b_next = torch.cat([self.belief_head.mean(all_alphas[t + 1][1]) for t in usable], dim=0)
                idx = torch.tensor([obs_action_pos[int(actions[t].item())] for t in usable],
                                   dtype=torch.long, device=self.device)
                sh_term = self.deception.shaping_model_loss(b_prev, idx, b_next)

            loss = (pi_loss
                    + self.value_coef * v_loss
                    - self.entropy_coef * entropy
                    + self.kl_weight * kl_term
                    + self.evidential_coef * ev_term
                    + self.shaping_coef * sh_term)

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters())
                + list(self.belief_head.parameters())
                + list(self.policy_head.parameters())
                + list(self.deception.parameters()),
                self.max_grad_norm,
            )
            self.opt.step()

            pi_l += float(pi_loss.item()); v_l += float(v_loss.item())
            ent += float(entropy.item()); kl_l += float(kl_term.item())
            ev_l += float(ev_term.item()); sh_l += float(sh_term.item())
            steps += 1

        return {
            "pi_loss": pi_l / steps,
            "v_loss": v_l / steps,
            "entropy": ent / steps,
            "kl_to_target": kl_l / steps,
            "evidential_loss": ev_l / steps,
            "shaping_loss": sh_l / steps,
            "tau_v": float(self.deception.tau_v.item()),
            "tau_d": float(self.deception.tau_d.item()),
        }

    def _state_dict(self):
        return {
            "encoder": self.encoder.state_dict(),
            "belief_head": self.belief_head.state_dict(),
            "policy_head": self.policy_head.state_dict(),
            "deception": self.deception.state_dict(),
            "opt": self.opt.state_dict(),
            "target_b1": self._target_b1.detach().cpu().numpy(),
            "K": self.K,
            "belief_dim": self.belief_dim,
            "belief_head_name": self.belief_head_name,
        }

    def _load_state_dict(self, state):
        self.encoder.load_state_dict(state["encoder"])
        self.belief_head.load_state_dict(state["belief_head"])
        self.policy_head.load_state_dict(state["policy_head"])
        if "deception" in state:
            self.deception.load_state_dict(state["deception"])
        if "target_b1" in state:
            target = torch.as_tensor(state["target_b1"], dtype=torch.float32, device=self.device)
            if isinstance(self._target_b1, nn.Parameter):
                with torch.no_grad():
                    self._target_b1.copy_(target)
            else:
                self._target_b1 = target
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])

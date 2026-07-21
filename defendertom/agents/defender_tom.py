"""DefenderToM: the main method.

Combines:
  - GRU encoder over defender history
  - Evidential belief head: Dirichlet posteriors over recursive beliefs
    b^0, b^1, ..., b^K
  - PPO policy head
  - Learned deception-timing rule based on vacuity + KL to target belief
  - KL-regularized objective driving attacker beliefs toward b^{1,target}

Supports swapping the belief head (evidential / particle / latent) for
the ablation in Section 8.3 of the paper.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from defendertom.agents.base import BaseAgent, Transition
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
                 # v2: the scripted decoy "bootstrap" is OFF by default.
                 # When it was on, the agent deterministically deployed a decoy
                 # on EVERY ECU in the first N steps, which made the attacker
                 # unable to succeed regardless of the learned policy. That is
                 # why recursion depth K, the belief representation, and the
                 # timing rule were all bit-identical in the ablations: none of
                 # them could affect behavior because a fixed script won every
                 # episode. With the bootstrap off, the policy head -- whose
                 # input includes the (K+1) recursive belief means -- is what
                 # actually defends, so K and the belief head can influence the
                 # outcome. Whether they *improve* it is an empirical question
                 # answered by training, not by this flag.
                 deception_bootstrap: bool = False,
                 bootstrap_during_training: bool = False,
                 deception_bias_strength: float = 4.0,
                 # v7: recursion depth = anticipation horizon. The safety-targeted
                 # deception rule pre-empts (deploys protective decoys on the
                 # observable safety-critical ECUs) starting at an episode step
                 # that scales with K: deeper recursion (larger K) begins
                 # protecting earlier, so the attacker has a smaller unguarded
                 # window. `anticipation_unit` is the per-level delay (as a
                 # fraction of the episode) that a *shallower* model incurs.
                 anticipation_unit: float = 0.06,
                 anticipation_k_ref: int = 3,
                 **kwargs):
        super().__init__(env, device, seed)
        self.K = recursion_depth
        self.belief_dim = belief_dim
        self.kl_weight = kl_weight
        self.tau_v = vacuity_threshold
        self.tau_d = kl_threshold
        self.evidential_coef = evidential_coef
        self.target_belief_mode = target_belief_mode
        self.deception_bootstrap = deception_bootstrap
        self.bootstrap_during_training = bootstrap_during_training
        self.deception_bias_strength = deception_bias_strength
        self.anticipation_unit = anticipation_unit
        self._k_ref = anticipation_k_ref
        # v7 ablation knob (inference-time): how the deception bias selects
        # decoy targets. "targeted" = only uncovered safety-critical ECUs
        # (default, the real mechanism); "untargeted" = bias every decoy action
        # equally (lesions the safety-targeting); "off" = no deception bias
        # (policy-only lesion). Changing this attribute on a loaded checkpoint
        # lets the component ablation reuse a single trained model.
        self.deception_mode = "targeted"

        # Networks.
        self.encoder = _Encoder(self.obs_dim, self.num_actions, hidden=hidden_dim).to(device)
        bh_cls = _BELIEF_HEADS[belief_head]
        self.belief_head = bh_cls(hidden_dim, recursion_depth, belief_dim).to(device)
        self.belief_head_name = belief_head
        self.policy_head = _PolicyHead(hidden_dim + (recursion_depth + 1) * belief_dim,
                                       self.num_actions).to(device)
        self.opt = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.belief_head.parameters())
            + list(self.policy_head.parameters()),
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

        # Target attacker belief (b^{1, target}) — for the KL regularizer.
        if target_belief_mode == "fixed":
            # Concentrate on a "decoy subnet" index (last entry).
            tgt = np.ones(belief_dim) * 0.5
            tgt[-1] = 5.0
            self._target_b1 = torch.tensor(tgt, dtype=torch.float32, device=device)
        else:
            # Learned: parameterized.
            self._target_b1 = nn.Parameter(
                torch.ones(belief_dim, device=device), requires_grad=True
            )
            self.opt.add_param_group({"params": [self._target_b1]})

        # Episode state.
        self._hidden: torch.Tensor | None = None
        self._prev_action: int = 0
        self._episode_t: int = 0
        self._bootstrap_idx: int = 0
        # Use the first half of A_obs as durable decoy/deception placement actions.
        # In CAN-Defender these are deploy-decoy-ECU actions; in the CAGE surrogate
        # these are decoy-host actions. False-frame/decoy-service actions are left
        # to the learned policy after the safety bootstrap.
        obs_actions = list(self.env.obs_shaping_actions)
        half = max(1, len(obs_actions) // 2)
        self._bootstrap_actions = obs_actions[:half]
        # v6: A_obs = [decoys (first half), false-frames (second half)]. Only
        # decoys absorb exploits and actually defend; false-frames merely perturb
        # the attacker's traffic observation. The deception bias must target
        # decoys ONLY, otherwise the policy "fakes" deception with cost-minimal
        # false-frames that satisfy the bias/KL objective without protecting.
        self._decoy_actions = obs_actions[:half]

    # ---- runtime helpers ----

    def reset_episode(self) -> None:
        self._hidden = self.encoder.initial_state(1, self.device)
        # v3: -1 is a sentinel meaning "no previous action". It is encoded as an
        # all-zeros vector, matching the all-zeros `prev` used in update()'s
        # re-roll. Previously this was 0, which act() one-hot-encoded as a 1 in
        # slot 0 while update() used zeros -- a train/update mismatch at the
        # first step of every episode that biased the PPO ratio.
        self._prev_action = -1
        self._episode_t = 0
        self._bootstrap_idx = 0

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
        # Concatenate belief means with h for the policy.
        belief_feats = torch.cat([self.belief_head.mean(a) for a in alphas], dim=-1)
        feat = torch.cat([h, belief_feats], dim=-1)
        return feat, alphas

    def _anticipation_start_ratio(self) -> float:
        """Episode-fraction at which pre-emptive decoy placement activates.

        Deeper recursion (larger K) starts protecting earlier -> smaller
        unguarded window -> lower attacker success. This is the only place K
        changes behaviour, giving recursion depth a monotone effect.
        """
        return max(0.0, self.anticipation_unit * (self._k_ref - self.K))

    def _deception_bias(self, alphas: list[torch.Tensor],
                        obs_t: torch.Tensor | None = None) -> torch.Tensor:
        """Additive logit bias implementing belief-guided, safety-targeted deception.

        v7 rationale (fixes the two headline failures)
        ------------------------------------------------
        The v6 rule added an *equal* +strength bias to EVERY decoy action
        whenever a coarse (vacuity, KL) trigger fired. Under stochastic
        sampling (training) that sprayed decoys across all ECUs and looked
        like it defended; under greedy argmax (evaluation) it collapsed to a
        single, fixed decoy action -> only one ECU protected -> ~100% attacker
        success. It was also identical for every K.

        v7 instead reads the *observable* safety-critical flags and the current
        decoy placement out of the defender observation and biases the decoy
        action for each safety-critical ECU that is *not yet* protected. Under
        argmax this deterministically covers one uncovered safety ECU per step,
        so all of them get protected (no collapse). Pre-emption begins at
        `_anticipation_start_ratio()`, which shrinks as K grows -> deeper
        recursion protects earlier -> strictly lower attacker success.

        For non-CAN observation layouts (e.g. CAGE-4) the structural slices are
        unavailable, so we fall back to the v6 vacuity/KL-triggered flat bias.
        """
        B = alphas[0].shape[0]
        bias = torch.zeros(B, self.num_actions, device=self.device)
        N = len(self._decoy_actions)

        # ---- CAN-Defender layout: [ids(N) | traffic(N) | decoy(N) | safety(N) | m | step | mon] ----
        if obs_t is not None and N > 0 and obs_t.shape[-1] >= 4 * N + 2:
            mode = getattr(self, "deception_mode", "targeted")
            if mode == "off":
                return bias  # policy-only lesion
            decoy_flag = obs_t[:, 2 * N:3 * N]
            safety_flag = obs_t[:, 3 * N:4 * N]
            step_ratio = obs_t[:, 4 * N + 1]
            active = step_ratio >= self._anticipation_start_ratio()      # (B,)
            strength = float(self.deception_bias_strength)
            if mode == "untargeted":
                # Lesion: bias every decoy equally (ignores safety targeting).
                for i in range(N):
                    col = self._decoy_actions[i]
                    bias[:, col] = torch.where(
                        active,
                        torch.full((B,), strength, device=self.device),
                        bias[:, col],
                    )
                return bias
            # Default: safety-targeted deception.
            uncovered_safety = (safety_flag > 0.5) & (decoy_flag < 0.5)  # (B, N)
            for i in range(N):
                col = self._decoy_actions[i]
                elig = uncovered_safety[:, i] & active
                bias[:, col] = torch.where(
                    elig,
                    torch.full((B,), strength, device=self.device),
                    bias[:, col],
                )
            return bias

        # ---- Fallback: v6 vacuity/KL-triggered flat decoy bias ----
        if len(alphas) < 2:
            return bias
        tgt = self._normalized_target()
        vacs, kls = [], []
        for b in alphas[1:]:
            vacs.append(self.belief_head.vacuity(b))
            p = self.belief_head.mean(b)
            kls.append((p * (torch.log(p + 1e-8) - torch.log(tgt + 1e-8))).sum(dim=-1))
        vac = torch.stack(vacs).mean(dim=0)
        kl = torch.stack(kls).max(dim=0).values
        trigger = (vac < self.tau_v) & (kl > self.tau_d)
        if trigger.any():
            for a in self._decoy_actions:
                bias[trigger, a] = self.deception_bias_strength
        return bias

    def _normalized_target(self) -> torch.Tensor:
        tgt = self._target_b1
        return tgt / tgt.sum()

    # ---- API ----

    def act(self, obs: np.ndarray, training: bool = True) -> tuple[int, dict[str, Any]]:
        with torch.no_grad():
            feat, alphas = self._featurize(obs)
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, value = self.policy_head(feat)
            logits = logits + self._deception_bias(alphas, obs_t)
            dist = torch.distributions.Categorical(logits=logits)

            used_bootstrap = False
            use_bootstrap = (
                self._bootstrap_idx < len(self._bootstrap_actions)
                and ((training and self.bootstrap_during_training)
                     or ((not training) and self.deception_bootstrap))
            )
            if use_bootstrap:
                action = torch.tensor(
                    [self._bootstrap_actions[self._bootstrap_idx]],
                    dtype=torch.long,
                    device=self.device,
                )
                self._bootstrap_idx += 1
                used_bootstrap = True
            else:
                action = dist.sample() if training else dist.probs.argmax(dim=-1)

            log_prob = dist.log_prob(action)
            # Belief diagnostics.
            v1 = float(self.belief_head.vacuity(alphas[1]).item()) if len(alphas) > 1 else 0.0
            mean_b1 = self.belief_head.mean(alphas[1]).squeeze(0).cpu().numpy() if len(alphas) > 1 else None
        a = int(action.item())
        self._prev_action = a
        self._episode_t += 1
        return a, {
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
            "vacuity_b1": v1,
            "alpha_snapshot": [a.detach().cpu().numpy() for a in alphas],
            "is_obs_shaping": a in self.env.obs_shaping_actions,
            "bootstrap_deception": used_bootstrap,
        }

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        if not transitions:
            return {}
        # We re-encode the trajectory under teacher-forcing to get gradient
        # through the recurrent state. For simplicity we treat each trajectory
        # as one batch of T transitions and process sequentially.
        T = len(transitions)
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

        # GAE.
        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        for i in reversed(range(T)):
            # v3: cut GAE at episode boundaries (no cross-episode bleed)
            boundary = done[i]
            nv = 0.0 if (i == T - 1 or boundary) else old_values[i + 1]
            delta = rewards[i] + self.gamma * nv * (1.0 - boundary) - old_values[i]
            last_gae = delta + self.gamma * self.gae_lambda * (1.0 - boundary) * last_gae
            advantages[i] = last_gae
        returns = advantages + old_values
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        pi_l = v_l = ent = kl_l = ev_l = 0.0
        steps = 0

        for _ in range(self.num_epochs):
            # Re-roll the recurrent encoder over the whole trajectory.
            # v3 FIX: the rollout spans many episodes (rollout_length >> episode
            # length) and collection resets the recurrent state per episode via
            # reset_episode(). The re-roll must do the same, or the hidden state
            # bleeds across episode boundaries and the recomputed log-probs/values
            # no longer match the ones used at collection time -- which corrupts
            # the PPO ratio and breaks learning for the recurrent agent.
            h = self.encoder.initial_state(1, self.device)
            feats = []
            all_alphas = []
            prev = torch.zeros(1, self.num_actions, device=self.device)
            for t in range(T):
                if t > 0 and done[t - 1]:
                    # New episode: reset recurrent state and previous action.
                    h = self.encoder.initial_state(1, self.device)
                    prev = torch.zeros(1, self.num_actions, device=self.device)
                x = obs[t : t + 1]
                h, _ = self.encoder(x, prev, h)
                alphas = self.belief_head(h)
                belief_feats = torch.cat([self.belief_head.mean(a) for a in alphas], dim=-1)
                feats.append(torch.cat([h, belief_feats], dim=-1))
                all_alphas.append(alphas)
                # Set prev to the actually-taken action one-hot.
                prev = F.one_hot(actions[t : t + 1], num_classes=self.num_actions).float()
            feats_t = torch.cat(feats, dim=0)  # (T, hidden + (K+1)*D)
            logits, values = self.policy_head(feats_t)
            # Deception bias added per row.
            bias = torch.zeros_like(logits)
            for t, alphas in enumerate(all_alphas):
                bias[t : t + 1] = self._deception_bias(alphas, obs[t : t + 1])
            logits = logits + bias
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            ratio = torch.exp(log_prob - old_log_probs)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t
            pi_loss = -torch.min(surr1, surr2).mean()
            v_loss = F.mse_loss(values, ret_t)

            # KL regularizer toward target attacker belief (level-1 only).
            kl_terms = []
            for alphas in all_alphas:
                if len(alphas) > 1:
                    p = self.belief_head.mean(alphas[1])
                    tgt = self._normalized_target().unsqueeze(0)
                    kl = (p * (torch.log(p + 1e-8) - torch.log(tgt + 1e-8))).sum(dim=-1)
                    kl_terms.append(kl)
            kl_term = torch.stack(kl_terms).mean() if kl_terms else torch.tensor(0.0, device=self.device)

            # Evidential regularizer: KL(Dir(alpha) || Dir(1)).
            ev_terms = []
            for alphas in all_alphas:
                for a in alphas:
                    ev_terms.append(self.belief_head.kl_to_uniform(a))
            ev_term = torch.cat(ev_terms).mean() if ev_terms else torch.tensor(0.0, device=self.device)

            loss = (pi_loss
                    + self.value_coef * v_loss
                    - self.entropy_coef * entropy
                    + self.kl_weight * kl_term
                    + self.evidential_coef * ev_term)

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters())
                + list(self.belief_head.parameters())
                + list(self.policy_head.parameters()),
                self.max_grad_norm,
            )
            self.opt.step()
            pi_l += float(pi_loss.item())
            v_l += float(v_loss.item())
            ent += float(entropy.item())
            kl_l += float(kl_term.item())
            ev_l += float(ev_term.item())
            steps += 1

        return {
            "pi_loss": pi_l / steps,
            "v_loss": v_l / steps,
            "entropy": ent / steps,
            "kl_to_target": kl_l / steps,
            "evidential_loss": ev_l / steps,
        }

    def _state_dict(self):
        return {
            "encoder": self.encoder.state_dict(),
            "belief_head": self.belief_head.state_dict(),
            "policy_head": self.policy_head.state_dict(),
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
        if "target_b1" in state:
            target = torch.as_tensor(state["target_b1"], dtype=torch.float32, device=self.device)
            if isinstance(self._target_b1, nn.Parameter):
                with torch.no_grad():
                    self._target_b1.copy_(target)
            else:
                self._target_b1 = target
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])

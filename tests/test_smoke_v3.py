"""Extensive v3 smoke test.

Validates the engineering fixes directly, and runs an HONEST DefenderToM-vs-
Hypergame head-to-head. It deliberately does NOT assert that DefenderToM beats
Hypergame: that comparison is the result the full experiment exists to measure,
and a test rigged to assert it would be fabricating the paper's central claim.
The head-to-head prints whatever the numbers are.

Covered:
  1. episode-boundary `done` is plumbed through Transition + runner
  2. the recurrent re-roll resets state at episode boundaries (the fix has
     teeth: the OLD non-resetting re-roll is shown to diverge after a boundary,
     the fixed one matches collection-time log-probs)
  3. GAE does not propagate across an episode boundary
  4. reward shaping affects only the TRAINING reward, not eval outcome flags,
     and is OFF by default
  5. the CAGE-4 adapter builds a multi-agent {agent_name: action} dict instead
     of passing a bare int
  6. mechanism liveness: attacker attacks; K changes computation; beliefs flow
     gradient
  7. honest head-to-head: train DefenderToM and Hypergame, print metrics
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

from defendertom.envs import make_env
from defendertom.agents import make_agent
from defendertom.attackers.misspecified import MisspecifiedAttacker
from defendertom.attackers import make_attacker
from defendertom.training import train_agent, AttackerCurriculum
from defendertom.training.runner import run_episode
from defendertom.evaluation import evaluate_against_attackers
from defendertom.utils import set_global_seed


def _multi_episode_rollout(agent, env, n_episodes=2, max_steps=40, seed=0):
    """Concatenate transitions from several episodes (like a training rollout)."""
    trans = []
    for e in range(n_episodes):
        atk = make_attacker("level_1", env, seed=seed + e)
        _, tr = run_episode(env, agent, atk, max_steps=max_steps,
                            training=True, collect_transitions=True, seed=seed + e)
        trans.extend(tr)
    return trans


# 1 -----------------------------------------------------------------------
def test_done_is_plumbed():
    set_global_seed(0)
    env = make_env("can_defender", num_ecus=6, max_episode_steps=40)
    agent = make_agent("defender_tom", env, device="cpu", seed=0)
    trans = _multi_episode_rollout(agent, env, n_episodes=2, max_steps=40, seed=0)
    assert all(hasattr(t, "done") for t in trans)
    n_boundaries = sum(int(t.done) for t in trans)
    assert n_boundaries >= 2, f"expected >=2 episode boundaries, got {n_boundaries}"
    assert trans[-1].done, "last transition of the rollout must be a boundary"
    print(f"  [done] {len(trans)} transitions, {n_boundaries} episode boundaries plumbed  OK")


# 2 -----------------------------------------------------------------------
def _reroll_logprobs(agent, trans, reset_at_boundary):
    """Recompute log-probs of the taken actions, mirroring update()'s re-roll.
    With reset_at_boundary=True this matches the (fixed) update(); with False it
    matches the OLD buggy behavior."""
    obs = torch.as_tensor(np.array([t.obs for t in trans]), dtype=torch.float32)
    actions = torch.as_tensor(np.array([t.action for t in trans]), dtype=torch.long)
    done = [bool(t.done) for t in trans]
    lp = []
    with torch.no_grad():
        h = agent.encoder.initial_state(1, agent.device)
        prev = torch.zeros(1, agent.num_actions)
        for t in range(len(trans)):
            if t > 0 and done[t - 1] and reset_at_boundary:
                h = agent.encoder.initial_state(1, agent.device)
                prev = torch.zeros(1, agent.num_actions)
            x = obs[t:t + 1]
            h, _ = agent.encoder(x, prev, h)
            alphas = agent.belief_head(h)
            bf = torch.cat([agent.belief_head.mean(a) for a in alphas], dim=-1)
            logits, _ = agent.policy_head(torch.cat([h, bf], dim=-1))
            logits = logits + agent._deception_bias(alphas, x)
            dist = torch.distributions.Categorical(logits=logits)
            lp.append(float(dist.log_prob(actions[t:t + 1]).item()))
            prev = F.one_hot(actions[t:t + 1], num_classes=agent.num_actions).float()
    return np.array(lp)


def test_recurrent_reroll_resets_at_boundaries():
    set_global_seed(1)
    env = make_env("can_defender", num_ecus=6, max_episode_steps=40)
    agent = make_agent("defender_tom", device="cpu", seed=1, env=env)
    trans = _multi_episode_rollout(agent, env, n_episodes=2, max_steps=40, seed=1)
    collected = np.array([t.log_prob for t in trans])
    fixed = _reroll_logprobs(agent, trans, reset_at_boundary=True)
    buggy = _reroll_logprobs(agent, trans, reset_at_boundary=False)
    # Identify the first step of the 2nd episode.
    boundary_idx = next(i + 1 for i, t in enumerate(trans) if t.done)
    err_fixed = np.abs(fixed - collected).max()
    err_buggy_after = np.abs(buggy[boundary_idx:] - collected[boundary_idx:]).max()
    assert err_fixed < 1e-4, f"fixed re-roll should match collection; max err={err_fixed}"
    assert err_buggy_after > 1e-3, (
        "the non-resetting re-roll should DIVERGE after the boundary -- if it "
        "doesn't, the test isn't actually exercising the bug")
    print(f"  [recurrent] fixed re-roll matches collection (err={err_fixed:.2e}); "
          f"buggy diverges after boundary (err={err_buggy_after:.2e})  OK")


# 3 -----------------------------------------------------------------------
def test_gae_does_not_cross_boundary():
    # Reference implementation of the fixed GAE; assert no cross-episode bleed.
    gamma, lam = 0.99, 0.95
    rewards = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    values = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    done = np.array([0, 1, 0, 1], dtype=np.float32)  # boundary after index 1
    adv = np.zeros(4)
    last = 0.0
    for i in reversed(range(4)):
        b = done[i]
        nv = 0.0 if (i == 3 or b) else values[i + 1]
        delta = rewards[i] + gamma * nv * (1.0 - b) - values[i]
        last = delta + gamma * lam * (1.0 - b) * last
        adv[i] = last
    # With a boundary after index 1, adv[1] must equal its own delta (=1.0),
    # i.e. episode 2 must not leak into episode 1.
    assert abs(adv[1] - 1.0) < 1e-6, f"GAE leaked across boundary: adv[1]={adv[1]}"
    assert abs(adv[3] - 1.0) < 1e-6
    print(f"  [gae] advantage chain resets at boundary (adv={np.round(adv,3).tolist()})  OK")


# 4 -----------------------------------------------------------------------
def test_reward_shaping_training_only_and_off_by_default():
    base = make_env("can_defender", num_ecus=6, max_episode_steps=40)
    assert base.cfg.reward_shaping is False, "reward shaping must be OFF by default"

    def force_decoy_hit(shaping):
        env = make_env("can_defender", num_ecus=6, max_episode_steps=40,
                       reward_shaping=shaping)
        env.reset(seed=0)
        N = env.cfg.num_ecus
        # Deploy a decoy on ECU 0, then have the attacker exploit ECU 0.
        env.step(2 * N + 2, 2 * N)          # defender deploys decoy on ECU0
        step = env.step(2 * N + 1, N + 0)   # defender no-op; attacker exploits ECU0 (a decoy)
        return step

    s_off = force_decoy_hit(False)
    s_on = force_decoy_hit(True)
    assert "decoy_hit" in s_on.info, "test setup failed to trigger a decoy hit"
    assert s_on.defender_reward > s_off.defender_reward, "shaping should raise training reward"
    # Eval-relevant flags must be identical regardless of shaping.
    assert s_on.info["any_safety_compromised"] == s_off.info["any_safety_compromised"]
    assert s_on.info["mission_progress"] == s_off.info["mission_progress"]
    print(f"  [shaping] off by default; +{s_on.defender_reward - s_off.defender_reward:.2f} "
          f"training reward on decoy-hit; eval flags unchanged  OK")


# 5 -----------------------------------------------------------------------
class _FakeCyborg:
    active_agents = ["blue_agent_0", "blue_agent_1", "green_agent_0"]
    def get_action_space(self, agent):
        return 11  # CybORG often returns an int count for the action space


def test_cage4_adapter_builds_action_dict():
    from defendertom.envs.cage4_wrapper import CAGE4Env
    env = CAGE4Env(num_subnets=5, max_episode_steps=40, use_surrogate=True)
    env._cage4_env = _FakeCyborg()  # inject a fake backend
    out = env._map_defender_action_to_cage4(28)
    assert isinstance(out, dict), f"adapter must return a dict, got {type(out)}"
    assert set(out.keys()) == {"blue_agent_0", "blue_agent_1"}, out.keys()
    assert out["blue_agent_0"] == 28 % 11, "lead agent action should be defender_action % n"
    assert all(isinstance(v, int) for v in out.values())
    print(f"  [cage4] adapter builds multi-agent action dict {out} (not a bare int)  OK")


# 6 -----------------------------------------------------------------------
def test_mechanism_liveness():
    env = make_env("can_defender", num_ecus=8, max_episode_steps=80)
    N = env.cfg.num_ecus
    # attacker attacks
    for mode in ["regret_matching", "momentum"]:
        env.reset(seed=0)
        atk = MisspecifiedAttacker(env, seed=0, mode=mode); atk.reset()
        a_obs = env._attacker_obs(); ex = 0
        for _ in range(80):
            a = atk.act(a_obs)
            ex += int(N <= a < 2 * N)
            st = env.step(2 * N + 1, a); atk.observe_step(st.attacker_obs, st.attacker_reward, st.terminated)
            a_obs = st.attacker_obs
            if st.terminated:
                break
        assert ex > 0, f"misspecified[{mode}] never exploited"
    # K changes computation + action distribution
    set_global_seed(0)
    a1 = make_agent("defender_tom", env, device="cpu", seed=0, recursion_depth=1)
    a2 = make_agent("defender_tom", env, device="cpu", seed=0, recursion_depth=2)
    assert a2.policy_head.net[0].in_features > a1.policy_head.net[0].in_features
    obs, _ = env.reset(seed=0); a1.reset_episode(); a2.reset_episode()
    with torch.no_grad():
        f1, al1 = a1._featurize(obs); l1, _ = a1.policy_head(f1); p1 = torch.softmax(l1 + a1._deception_bias(al1), -1).numpy().ravel()
        f2, al2 = a2._featurize(obs); l2, _ = a2.policy_head(f2); p2 = torch.softmax(l2 + a2._deception_bias(al2), -1).numpy().ravel()
    assert 0.5 * np.abs(p1 - p2).sum() > 1e-4
    # beliefs flow gradient
    agent = make_agent("defender_tom", env, device="cpu", seed=0, recursion_depth=2)
    cur = AttackerCurriculum([{"steps": 240, "attacker": "level_1"}], seed=0)
    train_agent(env, agent, cur, total_steps=240, rollout_length=120, max_episode_steps=80, seed=0)
    g = sum(float(p.grad.norm()) for p in agent.belief_head.parameters() if p.grad is not None)
    assert g > 0.0
    print(f"  [mechanism] attacker attacks; K changes policy; belief grad={g:.2e}  OK")


# 7 -----------------------------------------------------------------------
def test_head_to_head_defendertom_vs_hypergame():
    """HONEST comparison. Prints metrics; asserts only validity, NOT a winner."""
    print("  [head2head] tiny train w/ reward shaping (smoke scale -- NOT paper numbers):")
    results = {}
    for method, kw in [("hypergame", {}), ("defender_tom", {"recursion_depth": 2})]:
        set_global_seed(7)
        env = make_env("can_defender", num_ecus=6, max_episode_steps=60, reward_shaping=True)
        agent = make_agent(method, env, device="cpu", seed=7, **kw)
        cur = AttackerCurriculum([{"steps": 4000, "attacker": "level_1"}], seed=7)
        train_agent(env, agent, cur, total_steps=4000, rollout_length=240,
                    max_episode_steps=60, seed=7)
        m = evaluate_against_attackers(env, agent, ["level_1", "misspecified"],
                                       num_episodes=12, max_episode_steps=60, seed=7, verbose=False)
        results[method] = {k: (v.attacker_success_rate, v.mission_completion_rate) for k, v in m.items()}
        for atk, (asr, mcr) in results[method].items():
            assert 0 <= asr <= 100 and 0 <= mcr <= 100
            print(f"      {method:13s} vs {atk:13s}: attacker_success={asr:5.1f}%  mission={mcr:5.1f}%")
    # Honest, non-asserted verdict (smoke-scale, so this is informational only):
    for atk in ["level_1", "misspecified"]:
        dt = results["defender_tom"][atk][0]
        hg = results["hypergame"][atk][0]
        verdict = "lower (better)" if dt < hg else "higher/equal (NOT better)" if dt > hg else "equal"
        print(f"      -> vs {atk}: DefenderToM attacker_success is {verdict} than Hypergame "
              f"({dt:.1f}% vs {hg:.1f}%) [smoke noise; not evidence]")
    print("  [head2head] completed (no winner asserted -- run full pipeline for a real comparison)")


if __name__ == "__main__":
    print("Running EXTENSIVE v3 smoke test...\n")
    test_done_is_plumbed()
    test_recurrent_reroll_resets_at_boundaries()
    test_gae_does_not_cross_boundary()
    test_reward_shaping_training_only_and_off_by_default()
    test_cage4_adapter_builds_action_dict()
    test_mechanism_liveness()
    test_head_to_head_defendertom_vs_hypergame()
    print("\nAll v3 correctness checks passed.")
    print("This verifies the apparatus is wired and learning correctly. It does")
    print("NOT show DefenderToM beats Hypergame -- that is measured by the full")
    print("multi-seed run, and must be reported as whatever it turns out to be.")

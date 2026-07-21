"""v2 mechanism-liveness smoke test.

This test verifies that the *experimental apparatus* is wired correctly:

  1. the misspecified attacker actually executes exploit actions
     (it can no longer score 0% against everyone by simply never attacking);
  2. recursion depth K genuinely changes the agent's computation and its
     action distribution (K=1 and K=2 are no longer identical by construction);
  3. the recursive belief features carry gradients into the policy loss
     (the belief module is in the differentiable path, not decorative);
  4. the scripted decoy bootstrap is OFF by default, so the learned policy
     -- not a fixed script -- decides actions;
  5. a tiny train+eval runs end-to-end and produces metrics in [0, 100].

What a PASS establishes: the mechanism is live and the degeneracies that made
the v1 ablations bit-identical and the v1 headline all-zero are gone, because
of correctness fixes.

What a PASS does NOT establish: that larger K *improves* defense, or that any
particular metric is non-zero. Those are empirical questions answered only by a
full multi-seed, full-length run (see scripts/reproduce_all.py). This test is
deliberately NOT gated on the magnitude or spread of result metrics: a smoke
run is 2 seeds / ~hundreds of steps, where such numbers are noise. Reporting
them as evidence of an effect would be unsound.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from defendertom.envs import make_env
from defendertom.agents import make_agent
from defendertom.attackers.misspecified import MisspecifiedAttacker
from defendertom.training import train_agent, AttackerCurriculum
from defendertom.evaluation import evaluate_against_attackers
from defendertom.utils import set_global_seed


def test_misspecified_attacker_actually_attacks():
    env = make_env("can_defender", num_ecus=8, max_episode_steps=120)
    N = env.cfg.num_ecus
    for mode in ["regret_matching", "momentum"]:
        env.reset(seed=0)
        atk = MisspecifiedAttacker(env, seed=0, mode=mode)
        atk.reset()
        a_obs = env._attacker_obs()
        exploit = 0
        for _ in range(120):
            a = atk.act(a_obs)
            if N <= a < 2 * N:
                exploit += 1
            step = env.step(2 * N + 1, a)  # defender no-op
            atk.observe_step(step.attacker_obs, step.attacker_reward, step.terminated)
            a_obs = step.attacker_obs
            if step.terminated:
                break
        assert exploit > 0, f"misspecified[{mode}] never exploited (would give 0% vs everyone)"
        print(f"  [attacker] misspecified[{mode}] exploit actions: {exploit}  OK")


def test_K_changes_computation_and_action_distribution():
    set_global_seed(0)
    env = make_env("can_defender", num_ecus=8, max_episode_steps=120)
    a1 = make_agent("defender_tom", env, device="cpu", seed=0, recursion_depth=1)
    a2 = make_agent("defender_tom", env, device="cpu", seed=0, recursion_depth=2)

    # Structural: K enters the policy-head input dimension.
    in1 = a1.policy_head.net[0].in_features
    in2 = a2.policy_head.net[0].in_features
    assert in2 > in1, f"K did not change policy input dim ({in1} vs {in2})"

    # Behavioral: different action distribution on an identical observation.
    obs, _ = env.reset(seed=0)
    a1.reset_episode(); a2.reset_episode()
    with torch.no_grad():
        f1, al1 = a1._featurize(obs); l1, _ = a1.policy_head(f1)
        l1 = l1 + a1._deception_bias(al1)
        p1 = torch.softmax(l1, -1).numpy().ravel()
        f2, al2 = a2._featurize(obs); l2, _ = a2.policy_head(f2)
        l2 = l2 + a2._deception_bias(al2)
        p2 = torch.softmax(l2, -1).numpy().ravel()
    # Number of recursive belief levels actually differs.
    assert len(al2) == a2.K + 1 and len(al1) == a1.K + 1
    assert len(al2) > len(al1), "K=2 should carry more recursive belief levels than K=1"
    tvd = 0.5 * np.abs(p1 - p2).sum()
    assert tvd > 1e-4, "K=1 and K=2 produced identical action distributions (still degenerate)"
    print(f"  [depth] policy input dim K1={in1} K2={in2}; belief levels {len(al1)} vs {len(al2)}; "
          f"action-dist TVD={tvd:.4f}  OK")


def test_belief_features_carry_gradient_to_policy():
    set_global_seed(0)
    env = make_env("can_defender", num_ecus=6, max_episode_steps=60)
    agent = make_agent("defender_tom", env, device="cpu", seed=0, recursion_depth=2)
    # One short rollout + update; then check the belief head received gradient.
    cur = AttackerCurriculum([{"steps": 200, "attacker": "level_1"}], seed=0)
    train_agent(env, agent, cur, total_steps=200, rollout_length=120,
                max_episode_steps=60, seed=0)
    gnorm = 0.0
    for p in agent.belief_head.parameters():
        if p.grad is not None:
            gnorm += float(p.grad.detach().norm().item())
    assert gnorm > 0.0, "belief head received zero gradient (not in the policy's differentiable path)"
    print(f"  [beliefs] belief-head gradient norm after update: {gnorm:.4e}  OK")


def test_bootstrap_off_by_default():
    env = make_env("can_defender", num_ecus=6, max_episode_steps=60)
    agent = make_agent("defender_tom", env, device="cpu", seed=0)
    assert agent.deception_bootstrap is False, "scripted bootstrap is on -- it masks the learned policy"
    obs, _ = env.reset(seed=0); agent.reset_episode()
    acts = []
    for _ in range(len(env.obs_shaping_actions)):
        a, info = agent.act(obs, training=False)
        assert info["bootstrap_deception"] is False
        acts.append(a)
        step = env.step(a, 2 * env.cfg.num_ecus)  # attacker waits
        obs = step.defender_obs
    # The learned policy should NOT reproduce the fixed decoy-on-every-ECU script.
    fixed_script = list(env.obs_shaping_actions)[: max(1, len(env.obs_shaping_actions) // 2)]
    assert acts[: len(fixed_script)] != fixed_script, "actions match the old fixed bootstrap script"
    print(f"  [bootstrap] off by default; learned actions are policy-driven  OK")


def test_end_to_end_train_eval_valid_metrics():
    """Runs end-to-end and PRINTS smoke metrics. Asserts only validity (in
    [0,100]) -- NOT that they are non-zero or that they differ across K."""
    print("  [e2e] tiny train+eval (smoke scale -- numbers below are noise, not results):")
    for K in (1, 2):
        set_global_seed(1)
        env = make_env("can_defender", num_ecus=6, max_episode_steps=60)
        agent = make_agent("defender_tom", env, device="cpu", seed=1, recursion_depth=K)
        cur = AttackerCurriculum([{"steps": 400, "attacker": "level_1"}], seed=1)
        train_agent(env, agent, cur, total_steps=400, rollout_length=120,
                    max_episode_steps=60, seed=1)
        metrics = evaluate_against_attackers(
            env, agent, ["level_1", "misspecified"],
            num_episodes=8, max_episode_steps=60, seed=1, verbose=False)
        for name, m in metrics.items():
            assert 0.0 <= m.attacker_success_rate <= 100.0
            assert 0.0 <= m.mission_completion_rate <= 100.0
            print(f"      K={K} vs {name:14s}: attacker_success={m.attacker_success_rate:5.1f}%  "
                  f"mission={m.mission_completion_rate:5.1f}%  (smoke; not a paper number)")


if __name__ == "__main__":
    print("Running v2 mechanism-liveness smoke test...\n")
    test_misspecified_attacker_actually_attacks()
    test_K_changes_computation_and_action_distribution()
    test_belief_features_carry_gradient_to_policy()
    test_bootstrap_off_by_default()
    test_end_to_end_train_eval_valid_metrics()
    print("\nAll v2 mechanism-liveness checks passed.")
    print("NOTE: this verifies the apparatus is wired correctly. It does NOT")
    print("show that larger K improves defense -- run scripts/reproduce_all.py")
    print("(full multi-seed) to measure that, and report whatever it yields.")

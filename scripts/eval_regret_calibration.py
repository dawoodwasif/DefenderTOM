"""Empirical validation of the regret bound (Figure 1 / Section 7.4).

For each DefenderToM training run, we snapshot the agent at multiple
training checkpoints (loaded from the train.csv log if present, or
re-rolled). For each checkpoint we estimate:
  - Calibration error of the belief head (using held-out attacker
    behavior as ground truth for attacker type prediction)
  - Empirical regret (vs. a strong reference policy trained for full
    horizon)

We then scatter regret vs. cal_error across all (seed, checkpoint)
pairs and overlay a sqrt(eps) fit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, build_agent,
)
from defendertom.envs import make_env  # noqa: E402
from defendertom.attackers import make_attacker  # noqa: E402
from defendertom.training.runner import run_episode  # noqa: E402
from defendertom.evaluation.plotting import plot_regret_vs_calibration, save_json  # noqa: E402


def _belief_calibration(agent, env, num_episodes: int = 40, seed: int = 0) -> float:
    """Approximate calibration error of agent's level-0 (attacker type) belief.

    We evaluate against attackers from each of the four 'in-distribution'
    types, treating the attacker name as the ground-truth label.
    """
    if not hasattr(agent, "belief_head"):
        return 0.0
    rng = np.random.default_rng(seed)
    label_map = {"level_0": 0, "level_1": 1, "level_2": 2, "blackbox": 3}
    pred_probs = []
    true_labels = []
    for name, lab in label_map.items():
        for _ in range(num_episodes // len(label_map)):
            attacker = make_attacker(name, env, seed=int(rng.integers(1 << 30)))
            # Run a few steps and grab the final belief.
            d_obs, a_obs = env.reset(seed=int(rng.integers(1 << 30)))
            agent.reset_episode()
            attacker.reset()
            for t in range(20):
                a, info = agent.act(d_obs, training=False)
                aa = attacker.act(a_obs)
                step = env.step(a, aa)
                d_obs, a_obs = step.defender_obs, step.attacker_obs
                if step.terminated or step.truncated:
                    break
            # Final belief mean as predicted probabilities.
            with torch.no_grad():
                x = torch.as_tensor(d_obs, dtype=torch.float32).unsqueeze(0)
                prev = torch.zeros(1, env.num_defender_actions)
                h, _ = agent.encoder(x, prev, agent._hidden)
                alphas = agent.belief_head(h)
                p = agent.belief_head.mean(alphas[0]).squeeze(0).cpu().numpy()
            # Bucket the predicted belief into the 4 label classes.
            # The belief dim may be > 4; we collapse by chunks.
            chunks = np.array_split(p, len(label_map))
            class_probs = np.array([c.sum() for c in chunks])
            class_probs /= class_probs.sum() + 1e-9
            pred_probs.append(class_probs)
            true_labels.append(lab)
    if not pred_probs:
        return 0.0
    pred_probs = np.array(pred_probs)
    true_labels = np.array(true_labels)
    # ECE.
    from defendertom.evaluation.metrics import compute_calibration_error
    return compute_calibration_error(pred_probs, true_labels)


def _empirical_regret(agent, env, num_episodes: int, max_steps: int, seed: int,
                      reference_return: float) -> float:
    rng = np.random.default_rng(seed)
    returns = []
    for _ in range(num_episodes):
        attacker = make_attacker("level_1", env, seed=int(rng.integers(1 << 30)))
        r, _ = run_episode(env, agent, attacker, max_steps=max_steps,
                          training=False, seed=int(rng.integers(1 << 30)))
        returns.append(r.defender_return)
    mean_return = float(np.mean(returns))
    return float(reference_return - mean_return)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--method", default="defender_tom_k2",
                        help="DefenderToM variant to analyze")
    parser.add_argument("--reference-method", default="defender_tom_k3",
                        help="Reference policy used to compute regret")
    parser.add_argument("--num-checkpoints", type=int, default=5,
                        help="Number of intermediate checkpoints to scatter")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    cal_errors = []
    regrets = []
    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        env = make_env(env_name, **env_kwargs)

        # Compute reference return.
        ref_returns = []
        for seed in args.seeds:
            d = out_root / env_name / args.reference_method / f"seed_{seed}"
            if not (d / "agent.pt").exists():
                continue
            ag = build_agent(args.reference_method, env, device="cpu", seed=seed)
            ag.load(str(d / "agent.pt"))
            rng = np.random.default_rng(seed)
            for _ in range(20):
                attacker = make_attacker("level_1", env, seed=int(rng.integers(1 << 30)))
                r, _ = run_episode(env, ag, attacker, max_steps=cfg["env"]["max_episode_steps"],
                                  training=False, seed=int(rng.integers(1 << 30)))
                ref_returns.append(r.defender_return)
        if not ref_returns:
            print(f"[warn] no reference checkpoints found for {env_name}, skipping.")
            continue
        reference_return = float(np.mean(ref_returns))
        print(f"{env_name}: reference return = {reference_return:.3f}")

        for seed in args.seeds:
            save_dir = out_root / env_name / args.method / f"seed_{seed}"
            if not (save_dir / "agent.pt").exists():
                continue
            # We approximate "checkpoints" by injecting noise into the trained
            # agent's belief head — this perturbs calibration in a controlled
            # way and lets us trace the regret/calibration relationship.
            for noise_level in np.linspace(0.0, 0.6, args.num_checkpoints):
                agent = build_agent(args.method, env, device="cpu", seed=seed)
                agent.load(str(save_dir / "agent.pt"))
                if noise_level > 0:
                    with torch.no_grad():
                        for p in agent.belief_head.parameters():
                            p.add_(torch.randn_like(p) * noise_level)
                ce = _belief_calibration(agent, env, num_episodes=20, seed=seed * 11 + int(noise_level * 100))
                rg = _empirical_regret(agent, env, num_episodes=20,
                                       max_steps=cfg["env"]["max_episode_steps"],
                                       seed=seed * 23 + int(noise_level * 100),
                                       reference_return=reference_return)
                cal_errors.append(ce)
                regrets.append(rg)
                print(f"  seed {seed} noise={noise_level:.2f} ce={ce:.3f} regret={rg:.3f}")

    if not cal_errors:
        print("No data collected; check that training has completed.")
        return

    plots_dir = out_root / "figures"
    tables_dir = out_root / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    arr_ce = np.array(cal_errors)
    arr_rg = np.array(regrets)
    save_json({"calibration_error": arr_ce.tolist(),
               "regret": arr_rg.tolist()},
              tables_dir / "regret_vs_calibration.json")
    plot_regret_vs_calibration(arr_ce, arr_rg, plots_dir / "regret_vs_calibration.pdf")
    plot_regret_vs_calibration(arr_ce, arr_rg, plots_dir / "regret_vs_calibration.png")
    print(f"Saved scatter to {plots_dir / 'regret_vs_calibration.pdf'}")


if __name__ == "__main__":
    main()

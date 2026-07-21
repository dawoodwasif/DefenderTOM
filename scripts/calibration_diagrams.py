"""Appendix: Reliability diagrams for belief calibration.

For each trained DefenderToM seed, evaluates the level-0 belief
(attacker type) across rollouts and plots a reliability diagram
(predicted probability vs. empirical accuracy) per confidence bin.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, build_agent,
)
from defendertom.envs import make_env  # noqa: E402
from defendertom.attackers import make_attacker  # noqa: E402
from defendertom.evaluation.metrics import compute_calibration_error  # noqa: E402
from defendertom.evaluation.plotting import save_json  # noqa: E402


_ATTACKERS = ["level_0", "level_1", "level_2", "blackbox"]


def collect_predictions(agent, env, num_episodes_per_type: int = 30, seed: int = 0):
    """Returns (pred_probs[N,C], true_labels[N])."""
    rng = np.random.default_rng(seed)
    preds = []
    labels = []
    for ci, name in enumerate(_ATTACKERS):
        for _ in range(num_episodes_per_type):
            attacker = make_attacker(name, env, seed=int(rng.integers(1 << 30)))
            d_obs, a_obs = env.reset(seed=int(rng.integers(1 << 30)))
            agent.reset_episode()
            attacker.reset()
            # Run a few steps, then sample final belief.
            for t in range(20):
                a, _ = agent.act(d_obs, training=False)
                aa = attacker.act(a_obs)
                step = env.step(a, aa)
                d_obs, a_obs = step.defender_obs, step.attacker_obs
                if step.terminated or step.truncated:
                    break
            with torch.no_grad():
                x = torch.as_tensor(d_obs, dtype=torch.float32).unsqueeze(0)
                prev = torch.zeros(1, env.num_defender_actions)
                h, _ = agent.encoder(x, prev, agent._hidden)
                alphas = agent.belief_head(h)
                p = agent.belief_head.mean(alphas[0]).squeeze(0).cpu().numpy()
            # Collapse the higher-dimensional belief into 4 type-buckets.
            chunks = np.array_split(p, len(_ATTACKERS))
            class_probs = np.array([c.sum() for c in chunks])
            class_probs /= class_probs.sum() + 1e-9
            preds.append(class_probs)
            labels.append(ci)
    return np.array(preds), np.array(labels)


def reliability_data(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(np.float32)
    edges = np.linspace(0, 1, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    bin_acc = np.zeros(n_bins)
    bin_conf = np.zeros(n_bins)
    bin_count = np.zeros(n_bins)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & ((conf < hi) if i < n_bins - 1 else (conf <= hi))
        if m.sum() > 0:
            bin_acc[i] = acc[m].mean()
            bin_conf[i] = conf[m].mean()
            bin_count[i] = m.sum()
    return centers, bin_acc, bin_conf, bin_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--method", default="defender_tom_k2")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        all_centers = []
        all_acc = []
        all_conf = []
        all_count = []
        eces = []
        for seed in args.seeds:
            d = out_root / env_name / args.method / f"seed_{seed}"
            if not (d / "agent.pt").exists():
                continue
            env = make_env(env_name, **env_kwargs)
            agent = build_agent(args.method, env, device="cpu", seed=seed)
            agent.load(str(d / "agent.pt"))
            probs, labs = collect_predictions(agent, env,
                                              num_episodes_per_type=max(20, cfg["evaluation"]["episodes_per_attacker"] // 4),
                                              seed=seed * 19)
            c, a, cf, ct = reliability_data(probs, labs, n_bins=10)
            all_centers.append(c)
            all_acc.append(a)
            all_conf.append(cf)
            all_count.append(ct)
            eces.append(compute_calibration_error(probs, labs, n_bins=10))

        if not all_acc:
            continue
        acc_mean = np.mean(all_acc, axis=0)
        acc_std = np.std(all_acc, axis=0)
        ece_mean = float(np.mean(eces))
        ece_std = float(np.std(eces, ddof=1)) if len(eces) > 1 else 0.0

        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json({"env": env_name, "method": args.method,
                   "bin_centers": all_centers[0].tolist(),
                   "acc_mean": acc_mean.tolist(),
                   "acc_std": acc_std.tolist(),
                   "ece_mean": ece_mean, "ece_std": ece_std,
                   "per_seed_ece": eces},
                  tables_dir / f"calibration_{env_name}.json")

        fig, ax = plt.subplots(figsize=(4.5, 4.0))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Ideal")
        ax.errorbar(all_centers[0], acc_mean, yerr=acc_std, fmt="o-",
                    color="#D62728", capsize=3, markersize=6, linewidth=1.5,
                    label=f"DefenderToM (ECE={ece_mean:.3f}±{ece_std:.3f})",
                    markeredgecolor="black", markeredgewidth=0.5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted confidence")
        ax.set_ylabel("Empirical accuracy")
        ax.set_title(f"Belief calibration — {env_name}")
        ax.legend(loc="best", frameon=False)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
        fig.savefig(plots_dir / f"calibration_{env_name}.pdf", bbox_inches="tight")
        fig.savefig(plots_dir / f"calibration_{env_name}.png", bbox_inches="tight")
        plt.close(fig)

        print(f"\n--- {env_name}: belief calibration ---")
        print(f"  ECE mean ± std: {ece_mean:.3f} ± {ece_std:.3f}  (n={len(eces)} seeds)")


if __name__ == "__main__":
    main()

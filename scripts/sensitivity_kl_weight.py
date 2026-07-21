"""Appendix: Sensitivity to KL weight lambda in the defender objective.

Trains DefenderToM with lambda in {0, 0.01, 0.1, 0.3, 1.0} and reports
attacker success rate and deception efficacy.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config,
)
from defendertom.envs import make_env  # noqa: E402
from defendertom.agents import make_agent  # noqa: E402
from defendertom.attackers import make_attacker  # noqa: E402
from defendertom.training import train_agent, AttackerCurriculum  # noqa: E402
from defendertom.training.runner import run_episode  # noqa: E402
from defendertom.evaluation.plotting import save_json  # noqa: E402
from defendertom.utils import set_global_seed  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


_LAMBDAS = [0.0, 0.01, 0.1, 0.3, 1.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)

        results: dict[float, dict[str, list[float]]] = {
            lam: {"asr": [], "efficacy": []} for lam in _LAMBDAS
        }
        for lam in _LAMBDAS:
            for seed in args.seeds:
                set_global_seed(seed)
                env = make_env(env_name, **env_kwargs)
                agent = make_agent("defender_tom", env, device="cpu",
                                   seed=seed, recursion_depth=2, kl_weight=lam)
                curriculum = AttackerCurriculum(cfg["curriculum"]["schedule"], seed=seed)
                train_agent(env, agent, curriculum,
                            total_steps=cfg["curriculum"]["total_steps"],
                            rollout_length=cfg["ppo"]["rollout_length"],
                            max_episode_steps=cfg["env"]["max_episode_steps"],
                            seed=seed)
                rng = np.random.default_rng(seed * 53)
                asr, eff = [], []
                for _ in range(cfg["evaluation"]["episodes_per_attacker"]):
                    attacker = make_attacker("misspecified", env, seed=int(rng.integers(1 << 30)))
                    r, _ = run_episode(env, agent, attacker,
                                       max_steps=cfg["env"]["max_episode_steps"],
                                       training=False, seed=int(rng.integers(1 << 30)))
                    asr.append(float(r.attacker_succeeded) * 100)
                    eff.append(r.deception_efficacy * 100)
                results[lam]["asr"].append(float(np.mean(asr)))
                results[lam]["efficacy"].append(float(np.mean(eff)))

        # Plot.
        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json({"env": env_name, "results": {str(k): v for k, v in results.items()}},
                  tables_dir / f"kl_weight_sweep_{env_name}.json")

        fig, ax1 = plt.subplots(figsize=(5.0, 3.5))
        lams = list(results.keys())
        asr_means = [np.mean(results[l]["asr"]) for l in lams]
        asr_stds = [np.std(results[l]["asr"], ddof=1) if len(results[l]["asr"]) > 1 else 0 for l in lams]
        eff_means = [np.mean(results[l]["efficacy"]) for l in lams]
        eff_stds = [np.std(results[l]["efficacy"], ddof=1) if len(results[l]["efficacy"]) > 1 else 0 for l in lams]
        ax1.errorbar(lams, asr_means, yerr=asr_stds, marker="o", capsize=3,
                     color="#D62728", label="Attacker success (%)", linewidth=1.5)
        ax1.set_xlabel(r"KL weight $\lambda$")
        ax1.set_ylabel("Attacker success rate (%)", color="#D62728")
        ax1.tick_params(axis="y", labelcolor="#D62728")
        ax1.set_xscale("symlog", linthresh=0.01)
        ax2 = ax1.twinx()
        ax2.errorbar(lams, eff_means, yerr=eff_stds, marker="s", capsize=3,
                     color="#1F77B4", label="Deception efficacy (%)", linewidth=1.5)
        ax2.set_ylabel("Deception efficacy (%)", color="#1F77B4")
        ax2.tick_params(axis="y", labelcolor="#1F77B4")
        ax1.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
        ax2.spines["top"].set_visible(False)
        ax1.set_title(f"KL weight sweep — {env_name}")
        fig.savefig(plots_dir / f"kl_weight_sweep_{env_name}.pdf", bbox_inches="tight")
        fig.savefig(plots_dir / f"kl_weight_sweep_{env_name}.png", bbox_inches="tight")
        plt.close(fig)

        print(f"\n--- {env_name}: KL weight sweep ---")
        for lam in lams:
            print(f"  lambda={lam:.2f}: ASR {asr_means[lams.index(lam)]:.1f}±{asr_stds[lams.index(lam)]:.1f}  "
                  f"efficacy {eff_means[lams.index(lam)]:.1f}±{eff_stds[lams.index(lam)]:.1f}")


if __name__ == "__main__":
    main()

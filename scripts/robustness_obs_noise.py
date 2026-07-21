"""Appendix: Robustness to observation noise.

Adds Gaussian noise sigma to defender's observation at eval time
(no retraining) and reports attacker success rate as a function
of sigma in {0, 0.05, 0.1, 0.2, 0.4}.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, build_agent, _label_for,
)
from defendertom.envs import make_env  # noqa: E402
from defendertom.attackers import make_attacker  # noqa: E402
from defendertom.training.runner import run_episode  # noqa: E402
from defendertom.evaluation.plotting import save_json, PALETTE  # noqa: E402


_SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.4]


class _NoisyAgent:
    """Wraps a defender agent and injects Gaussian noise into its observations."""

    def __init__(self, base, sigma: float, seed: int = 0):
        self.base = base
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def reset_episode(self):
        self.base.reset_episode()

    def act(self, obs, training=False):
        noisy = obs + self.rng.normal(0, self.sigma, size=obs.shape).astype(obs.dtype)
        return self.base.act(noisy, training=training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--attacker", default="level_2")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        # {method: {sigma: [seed_asr...]}}
        data: dict[str, dict[float, list[float]]] = {}
        for method in args.methods:
            data[method] = {s: [] for s in _SIGMAS}
            for seed in args.seeds:
                d = out_root / env_name / method / f"seed_{seed}"
                if not (d / "agent.pt").exists():
                    continue
                env = make_env(env_name, **env_kwargs)
                agent = build_agent(method, env, device="cpu", seed=seed)
                agent.load(str(d / "agent.pt"))
                for sigma in _SIGMAS:
                    wrap = _NoisyAgent(agent, sigma, seed=seed * 1009)
                    rng = np.random.default_rng(seed * 31 + int(sigma * 1000))
                    asrs = []
                    n_ep = max(20, cfg["evaluation"]["episodes_per_attacker"] // 3)
                    for _ in range(n_ep):
                        attacker = make_attacker(args.attacker, env, seed=int(rng.integers(1 << 30)))
                        r, _ = run_episode(env, wrap, attacker,
                                           max_steps=cfg["env"]["max_episode_steps"],
                                           training=False, seed=int(rng.integers(1 << 30)))
                        asrs.append(float(r.attacker_succeeded) * 100)
                    data[method][sigma].append(float(np.mean(asrs)))

        # Plot.
        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json({"env": env_name, "attacker": args.attacker,
                   "sigmas": _SIGMAS,
                   "data": {m: {str(s): v for s, v in d.items()} for m, d in data.items()}},
                  tables_dir / f"obs_noise_{env_name}.json")

        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        for method in args.methods:
            label = _label_for(method)
            xs = []
            means = []
            stds = []
            for s in _SIGMAS:
                v = data[method][s]
                if not v:
                    continue
                xs.append(s)
                means.append(float(np.mean(v)))
                stds.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
            if not xs:
                continue
            color = PALETTE.get(label, None)
            ax.plot(xs, means, marker="o", color=color, label=label, linewidth=1.5)
            ax.fill_between(xs,
                            np.array(means) - np.array(stds),
                            np.array(means) + np.array(stds),
                            color=color, alpha=0.2, linewidth=0)
        ax.set_xlabel(r"Observation noise $\sigma$")
        ax.set_ylabel("Attacker success rate (%)")
        ax.set_title(f"Observation noise robustness — {env_name}")
        ax.legend(loc="best", frameon=False)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
        fig.savefig(plots_dir / f"obs_noise_{env_name}.pdf", bbox_inches="tight")
        fig.savefig(plots_dir / f"obs_noise_{env_name}.png", bbox_inches="tight")
        plt.close(fig)

        print(f"\n--- {env_name}: observation noise robustness ---")
        print("  sigma ->", "  ".join(f"{s:.2f}" for s in _SIGMAS))
        for method in args.methods:
            row = [_label_for(method)]
            for s in _SIGMAS:
                v = data[method][s]
                if v:
                    row.append(f"{np.mean(v):5.1f}")
                else:
                    row.append("  -  ")
            print("  " + "  ".join(row))


if __name__ == "__main__":
    main()

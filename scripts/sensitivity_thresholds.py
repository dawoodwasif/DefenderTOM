"""Appendix: Sensitivity analysis over deception thresholds (tau_v, tau_d).

For a trained DefenderToM agent, sweep tau_v and tau_d on a grid and
evaluate attacker success rate. Produces a heatmap.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, build_agent,
)
from defendertom.envs import make_env  # noqa: E402
from defendertom.attackers import make_attacker  # noqa: E402
from defendertom.training.runner import run_episode  # noqa: E402
from defendertom.evaluation.plotting import plot_sensitivity_heatmap, save_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--method", default="defender_tom_k2")
    parser.add_argument("--attacker", default="misspecified")
    parser.add_argument("--n-grid", type=int, default=5)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    tv_vals = list(np.linspace(0.1, 0.9, args.n_grid))
    td_vals = list(np.linspace(0.1, 1.5, args.n_grid))

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        grids: list[np.ndarray] = []  # one per seed
        for seed in args.seeds:
            d = out_root / env_name / args.method / f"seed_{seed}"
            if not (d / "agent.pt").exists():
                continue
            env = make_env(env_name, **env_kwargs)
            agent = build_agent(args.method, env, device="cpu", seed=seed)
            agent.load(str(d / "agent.pt"))
            G = np.zeros((len(td_vals), len(tv_vals)))
            for i, td in enumerate(td_vals):
                for j, tv in enumerate(tv_vals):
                    agent.tau_v = tv
                    agent.tau_d = td
                    rng = np.random.default_rng(seed * 31 + i * 7 + j)
                    succ = []
                    for _ in range(min(40, cfg["evaluation"]["episodes_per_attacker"])):
                        attacker = make_attacker(args.attacker, env, seed=int(rng.integers(1 << 30)))
                        r, _ = run_episode(env, agent, attacker,
                                           max_steps=cfg["env"]["max_episode_steps"],
                                           training=False, seed=int(rng.integers(1 << 30)))
                        succ.append(float(r.attacker_succeeded) * 100)
                    G[i, j] = float(np.mean(succ))
            grids.append(G)

        if not grids:
            print(f"[skip] no checkpoints for {env_name}")
            continue
        mean_grid = np.mean(grids, axis=0)
        std_grid = np.std(grids, axis=0)

        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json({"env": env_name, "method": args.method,
                   "attacker": args.attacker,
                   "tv_vals": tv_vals, "td_vals": td_vals,
                   "mean": mean_grid.tolist(), "std": std_grid.tolist()},
                  tables_dir / f"sensitivity_{env_name}.json")
        plot_sensitivity_heatmap(mean_grid, tv_vals, td_vals,
                                 plots_dir / f"sensitivity_{env_name}_mean.pdf",
                                 title=f"Attacker success (mean) — {env_name}")
        plot_sensitivity_heatmap(std_grid, tv_vals, td_vals,
                                 plots_dir / f"sensitivity_{env_name}_std.pdf",
                                 title=f"Attacker success (std) — {env_name}")
        plot_sensitivity_heatmap(mean_grid, tv_vals, td_vals,
                                 plots_dir / f"sensitivity_{env_name}_mean.png",
                                 title=f"Attacker success (mean) — {env_name}")
        print(f"\n--- {env_name} sensitivity (mean across seeds) ---")
        print("  tau_v ->", [f"{v:.2f}" for v in tv_vals])
        for i, td in enumerate(td_vals):
            print(f"  td={td:.2f}:", "  ".join(f"{mean_grid[i, j]:5.1f}" for j in range(len(tv_vals))))


if __name__ == "__main__":
    main()

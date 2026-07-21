"""Ablation 8.2: Components of the deception-timing rule.

Compares:
  - "Both" (vacuity AND KL thresholds, default DefenderToM)
  - "Vacuity only" (KL threshold = 0)
  - "KL only" (vacuity threshold = 1)
  - "None" (always deploy obs-shaping when policy allows)

Reports deception efficacy with mean ± std across seeds.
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
from defendertom.evaluation.plotting import plot_timing_ablation, save_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--method", default="defender_tom_k2")
    parser.add_argument("--attacker", default="level_2")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    configs = {
        "Both (DefenderToM)": (cfg["defender_tom"]["vacuity_threshold"],
                                cfg["defender_tom"]["kl_threshold"]),
        "Vacuity only":       (cfg["defender_tom"]["vacuity_threshold"], 0.0),
        "KL only":            (1.0, cfg["defender_tom"]["kl_threshold"]),
        "Always":             (1.0, 0.0),
    }

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        per_cfg: dict[str, list[float]] = {k: [] for k in configs}
        for seed in args.seeds:
            d = out_root / env_name / args.method / f"seed_{seed}"
            if not (d / "agent.pt").exists():
                continue
            for label, (tv, td) in configs.items():
                env = make_env(env_name, **env_kwargs)
                agent = build_agent(args.method, env, device="cpu", seed=seed)
                agent.load(str(d / "agent.pt"))
                agent.tau_v = tv
                agent.tau_d = td
                rng = np.random.default_rng(seed * 17)
                effs = []
                for _ in range(cfg["evaluation"]["episodes_per_attacker"]):
                    attacker = make_attacker(args.attacker, env, seed=int(rng.integers(1 << 30)))
                    r, _ = run_episode(env, agent, attacker,
                                       max_steps=cfg["env"]["max_episode_steps"],
                                       training=False, seed=int(rng.integers(1 << 30)))
                    effs.append(r.deception_efficacy * 100)
                per_cfg[label].append(float(np.mean(effs)))

        agg = {}
        for k, vals in per_cfg.items():
            if not vals:
                continue
            arr = np.asarray(vals)
            agg[k] = (float(arr.mean()),
                      float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)

        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json({"env": env_name, "components": agg, "per_seed": per_cfg},
                  tables_dir / f"ablation_timing_{env_name}.json")
        plot_timing_ablation(agg, plots_dir / f"ablation_timing_{env_name}.pdf")
        plot_timing_ablation(agg, plots_dir / f"ablation_timing_{env_name}.png")
        print(f"\n--- {env_name} : timing components (% efficacy) ---")
        for k, (m, s) in agg.items():
            print(f"  {k:25s}  {m:5.1f} ± {s:4.1f}")


if __name__ == "__main__":
    main()

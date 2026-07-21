"""Ablation 8.1: Recursion depth K in {1, 2, 3} across attacker sophistication.

Plots K on x-axis, attacker success rate on y-axis, one line per attacker.
Should show K=2 as sweet spot, with diminishing returns at K=3.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, eval_one_seed,
    aggregate_across_seeds,
)
from defendertom.evaluation.plotting import plot_recursion_depth_ablation, save_json  # noqa: E402


_DEPTH_METHODS = {1: "defender_tom_k1", 2: "defender_tom_k2", 3: "defender_tom_k3"}
_ATTACKERS = ["level_0", "level_1", "level_2", "blackbox", "misspecified"]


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
        by_depth: dict[int, dict[str, tuple[float, float]]] = {}
        for K, method in _DEPTH_METHODS.items():
            per_seed = {}
            for seed in args.seeds:
                d = out_root / env_name / method / f"seed_{seed}"
                if not (d / "agent.pt").exists():
                    continue
                metrics = eval_one_seed(method, env_name, env_kwargs, cfg, seed, str(d),
                                        attacker_names=_ATTACKERS)
                per_seed[seed] = metrics
            ag = aggregate_across_seeds(per_seed)
            by_depth[K] = {}
            for att in _ATTACKERS:
                if att not in ag:
                    continue
                asr = ag[att].get("attacker_success_rate", {"mean": 0.0, "std": 0.0})
                by_depth[K][att] = (asr["mean"], asr["std"])

        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json(by_depth, tables_dir / f"ablation_depth_{env_name}.json")
        # Only plot attacker keys that appear at every K (avoids KeyError
        # at smoke scale where some methods failed to train/eval).
        if by_depth:
            common_atts = set.intersection(*(set(v.keys()) for v in by_depth.values()))
            attacker_keys = [a for a in _ATTACKERS if a in common_atts]
        else:
            attacker_keys = []
        if attacker_keys:
            plot_recursion_depth_ablation(by_depth, plots_dir / f"ablation_depth_{env_name}.pdf",
                                          attacker_keys=attacker_keys)
            plot_recursion_depth_ablation(by_depth, plots_dir / f"ablation_depth_{env_name}.png",
                                          attacker_keys=attacker_keys)
        else:
            print(f"[skip plot] no attacker keys present at every K for {env_name}")
        print(f"\n--- {env_name} : attacker success vs K ---")
        for K in sorted(by_depth):
            row = [f"K={K}"] + [
                f"{by_depth[K][a][0]:.1f}±{by_depth[K][a][1]:.1f}" for a in _ATTACKERS if a in by_depth[K]
            ]
            print("  " + "   ".join(row))


if __name__ == "__main__":
    main()

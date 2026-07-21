"""Headline experiment: robustness under attacker-model misspecification.

Defenders are trained against a curriculum stopping at level-1, then
evaluated against the misspecified attacker (regret-matching). Reports
attacker-success-rate per method per environment with mean ± std across
seeds, and produces a grouped bar chart.

This produces Table 1 / Figure-headline in the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, eval_one_seed,
    aggregate_across_seeds, _label_for,
)
from defendertom.evaluation.plotting import plot_grouped_bar, save_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    # Collect: {env -> {method -> {seed -> {attacker -> metrics}}}}
    table: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
    raw: dict = {}
    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        per_method_per_seed = {}
        for method in args.methods:
            per_seed = {}
            for seed in args.seeds:
                save_dir = out_root / env_name / method / f"seed_{seed}"
                if not (save_dir / "agent.pt").exists():
                    print(f"[warn] missing checkpoint at {save_dir}; skip")
                    continue
                metrics = eval_one_seed(method, env_name, env_kwargs, cfg, seed,
                                        str(save_dir), attacker_names=["misspecified"])
                per_seed[seed] = metrics
            per_method_per_seed[method] = per_seed
        # Aggregate.
        agg = {}
        for method, per_seed in per_method_per_seed.items():
            ag = aggregate_across_seeds(per_seed)
            asr = ag.get("misspecified", {}).get("attacker_success_rate")
            if asr is None:
                continue
            agg[_label_for(method)] = (asr["mean"], asr["std"])
        table[env_name] = agg
        raw[env_name] = per_method_per_seed

    # Save outputs.
    plots_dir = out_root / "figures"
    tables_dir = out_root / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    save_json(table, tables_dir / "headline_misspecification.json")
    save_json(raw, tables_dir / "headline_misspecification_raw.json")
    plot_grouped_bar(table, plots_dir / "headline_misspecification.pdf",
                     ylabel="Attacker success rate (%)",
                     title="Robustness Under Misspecification")
    # Also save PNG for quick inspection.
    plot_grouped_bar(table, plots_dir / "headline_misspecification.png",
                     ylabel="Attacker success rate (%)",
                     title="Robustness Under Misspecification")

    print("\nTable 1 (Attacker success rate %, mean ± std):")
    # v3: be robust to envs/methods with no checkpoints (e.g. CAGE-4 not trained).
    table = {env: m for env, m in table.items() if m}  # drop empty envs
    if not table:
        print("  [no results: no checkpoints found for any env/method]")
        print("  (train first, or check --envs; CAGE-4 requires a validated CybORG)")
        return
    methods = sorted({m for env in table for m in table[env]})
    header = ["Method"] + list(table.keys())
    rows = [header]
    for m in methods:
        row = [m]
        for env in table:
            if m in table[env]:
                mean, std = table[env][m]
                row.append(f"{mean:.1f} ± {std:.1f}")
            else:
                row.append("--")  # method absent for this env
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for r in rows:
        print("  " + "  ".join(c.ljust(widths[i]) for i, c in enumerate(r)))

    print(f"\nFigure: {plots_dir / 'headline_misspecification.pdf'}")
    print(f"Table JSON: {tables_dir / 'headline_misspecification.json'}")


if __name__ == "__main__":
    main()

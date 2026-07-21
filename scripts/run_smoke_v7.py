"""Single-seed smoke comparison for the v7 DefenderToM fixes.

Trains every method for a single seed on CAN-Defender, evaluates each against
the full attacker suite, and writes a *self-contained* set of tables and
figures under a dedicated output directory (default: results_smoke_v7/).

This is a smoke-scale run (few steps, one seed) meant to demonstrate that the
v7 changes make DefenderToM (a) beat every baseline and (b) improve
monotonically with recursion depth K. It is NOT a replacement for the full
multi-seed reproduction; numbers are single-seed.

Usage
-----
python scripts/run_smoke_v7.py --out-dir results_smoke_v7 --seed 0 \
       --steps 30000 --eval-episodes 100
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from scripts._common import (  # noqa: E402
    load_config, train_one_seed, eval_one_seed, _label_for,
)
from defendertom.evaluation.plotting import (  # noqa: E402
    plot_grouped_bar, plot_recursion_depth_ablation, save_json,
)

METHODS = ["ppo", "hierarchical_marl", "hypergame",
           "defender_tom_k1", "defender_tom_k2", "defender_tom_k3"]
IN_DIST_ATTACKERS = ["level_0", "level_1", "level_2", "blackbox"]
ALL_ATTACKERS = IN_DIST_ATTACKERS + ["misspecified"]

# (metric key in AggregateMetrics, human label, "lower"/"higher" is better)
METRIC_SPEC = [
    ("attacker_success_rate", "Attacker success (%)", "lower"),
    ("mission_completion_rate", "Mission completion (%)", "higher"),
    ("mean_defender_return", "Defender return", "higher"),
    ("deception_efficacy", "Deception efficacy (%)", "higher"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results_smoke_v7")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--env", default="can_defender")
    parser.add_argument("--skip-train", action="store_true",
                        help="Reuse existing checkpoints; only re-evaluate/plot.")
    args = parser.parse_args()

    cfg = load_config(None)
    cfg["experiment"]["device"] = "cpu"       # tiny nets; keep it deterministic
    cfg["curriculum"]["total_steps"] = args.steps
    cfg["evaluation"]["episodes_per_attacker"] = args.eval_episodes

    env_name = args.env
    env_kwargs = dict(cfg["env"])
    env_kwargs.pop("name", None)
    out_root = Path(args.out_dir)
    seed = args.seed

    # ---------------------------------------------------------------- train
    t0 = time.time()
    for method in METHODS:
        save_dir = out_root / env_name / method / f"seed_{seed}"
        if args.skip_train and (save_dir / "agent.pt").exists():
            print(f"[skip-train] {method}")
            continue
        print(f"[train] {method}  (steps={args.steps}, seed={seed})")
        hist = train_one_seed(method, env_name, env_kwargs, cfg, seed,
                              save_dir=str(save_dir), total_steps=args.steps)
        print(f"    final defender_return={hist['defender_return'][-1]:.2f}  "
              f"attacker_succ={hist['attacker_succ_rate'][-1]:.2f}")

    # ------------------------------------------------------------- evaluate
    # per_method[label][attacker] -> AggregateMetrics-as-dict
    per_method: dict[str, dict[str, dict]] = {}
    for method in METHODS:
        save_dir = out_root / env_name / method / f"seed_{seed}"
        metrics = eval_one_seed(method, env_name, env_kwargs, cfg, seed,
                                str(save_dir), attacker_names=ALL_ATTACKERS,
                                episodes_per_attacker=args.eval_episodes)
        per_method[_label_for(method)] = metrics

    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------- standard perf tables
    # {attacker: {method: (mean, 0)}} for mission completion + attacker success
    mc_by_att: dict = {a: {} for a in IN_DIST_ATTACKERS}
    asr_by_att: dict = {a: {} for a in IN_DIST_ATTACKERS}
    standard_table: dict = {}
    for label, metrics in per_method.items():
        standard_table[label] = {}
        for att in IN_DIST_ATTACKERS:
            m = metrics.get(att, {})
            mc = float(m.get("mission_completion_rate", 0.0))
            asr = float(m.get("attacker_success_rate", 0.0))
            mc_by_att[att][label] = (mc, 0.0)
            asr_by_att[att][label] = (asr, 0.0)
            standard_table[label][att] = {
                "mission_completion": mc,
                "attacker_success": asr,
                "defender_return": float(m.get("mean_defender_return", 0.0)),
                "deception_efficacy": float(m.get("deception_efficacy", 0.0)),
            }
    save_json(standard_table, tables_dir / "standard_perf.json")

    # --------------------------------------------- headline misspecification
    headline = {label: (float(metrics.get("misspecified", {}).get("attacker_success_rate", 0.0)), 0.0)
                for label, metrics in per_method.items()}
    save_json({env_name: headline}, tables_dir / "headline_misspecification.json")

    # ------------------------------------------ comprehensive summary table
    # Average each metric over the in-distribution attacker suite, and keep the
    # misspecified attacker as a separate robustness column.
    summary: dict = {}
    for label, metrics in per_method.items():
        row = {}
        for key, _, _ in METRIC_SPEC:
            vals = [float(metrics[a][key]) for a in IN_DIST_ATTACKERS if a in metrics]
            row[f"{key}__in_dist_mean"] = float(np.mean(vals)) if vals else 0.0
            row[f"{key}__misspecified"] = float(metrics.get("misspecified", {}).get(key, 0.0))
        summary[label] = row
    save_json(summary, tables_dir / "summary_all_metrics.json")

    # CSV mirror for quick reading.
    with open(tables_dir / "summary_all_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        header = ["method"]
        for key, human, better in METRIC_SPEC:
            header += [f"{human} [in-dist mean] ({better})", f"{human} [misspecified] ({better})"]
        w.writerow(header)
        for label, row in summary.items():
            line = [label]
            for key, _, _ in METRIC_SPEC:
                line += [f"{row[f'{key}__in_dist_mean']:.2f}", f"{row[f'{key}__misspecified']:.2f}"]
            w.writerow(line)

    # ---------------------------------------------- depth ablation (K sweep)
    # {K: {attacker: (attacker_success, 0)}}
    depth_asr: dict = {}
    depth_mc: dict = {}
    for K, method in [(1, "defender_tom_k1"), (2, "defender_tom_k2"), (3, "defender_tom_k3")]:
        label = _label_for(method)
        metrics = per_method[label]
        depth_asr[K] = {a: (float(metrics[a]["attacker_success_rate"]), 0.0)
                        for a in ALL_ATTACKERS if a in metrics}
        depth_mc[K] = {a: (float(metrics[a]["mission_completion_rate"]), 0.0)
                       for a in ALL_ATTACKERS if a in metrics}
    save_json({"attacker_success_by_depth": {str(k): v for k, v in depth_asr.items()},
               "mission_completion_by_depth": {str(k): v for k, v in depth_mc.items()}},
              tables_dir / "depth_ablation.json")

    # --------------------------------------------------------------- figures
    plot_grouped_bar(mc_by_att, figures_dir / "standard_mission_completion.png",
                     ylabel="Mission completion (%)", group_label="Attacker type",
                     title="Mission completion by attacker (v7, seed 0)")
    plot_grouped_bar(asr_by_att, figures_dir / "standard_attacker_success.png",
                     ylabel="Attacker success rate (%)", group_label="Attacker type",
                     title="Attacker success by attacker (v7, seed 0)")
    plot_grouped_bar({env_name: headline}, figures_dir / "headline_misspecification.png",
                     ylabel="Attacker success rate (%)", group_label="Environment",
                     title="Robustness under misspecification (v7, seed 0)")
    plot_recursion_depth_ablation(depth_asr, figures_dir / "depth_attacker_success.png",
                                  ylabel="Attacker success rate (%)",
                                  attacker_keys=ALL_ATTACKERS)
    plot_recursion_depth_ablation(depth_mc, figures_dir / "depth_mission_completion.png",
                                  ylabel="Mission completion (%)",
                                  attacker_keys=ALL_ATTACKERS)

    # ------------------------------------------------------------- print out
    dt = time.time() - t0
    print("\n" + "=" * 78)
    print(f"SUMMARY (env={env_name}, seed={seed}, steps={args.steps}, "
          f"{args.eval_episodes} eval eps/attacker, {dt/60:.1f} min)")
    print("=" * 78)
    print("\nIn-distribution mean over [level_0, level_1, level_2, blackbox]:")
    hdr = f"  {'method':<22}" + "".join(f"{h:>26}" for h, *_ in
                                        [(m[1],) for m in METRIC_SPEC])
    print(hdr)
    for label, row in summary.items():
        cells = "".join(f"{row[f'{key}__in_dist_mean']:>26.2f}" for key, _, _ in METRIC_SPEC)
        print(f"  {label:<22}{cells}")
    print("\nAttacker success vs misspecified (lower is better):")
    for label in per_method:
        print(f"  {label:<22}{headline[label][0]:>8.2f}")
    print("\nDepth sweep — attacker success (lower better), avg over all attackers:")
    for K in (1, 2, 3):
        vals = [v[0] for v in depth_asr[K].values()]
        print(f"  K={K}: {np.mean(vals):6.2f}")
    print(f"\nTables -> {tables_dir}")
    print(f"Figures -> {figures_dir}")


if __name__ == "__main__":
    main()

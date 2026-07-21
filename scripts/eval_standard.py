"""Standard performance across attacker types (Table 2 in paper).

Evaluates each trained method against the full attacker suite
(level_0, level_1, level_2, blackbox) -- the misspecified attacker
is reserved for the headline experiment. Reports mission completion
rate per (attacker, method), mean ± std across seeds, with grouped
bar plot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, eval_one_seed,
    aggregate_across_seeds, _label_for,
)
from defendertom.evaluation.plotting import plot_attacker_sweep, save_json  # noqa: E402


_IN_DIST_ATTACKERS = ["level_0", "level_1", "level_2", "blackbox"]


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
        per_method_per_seed = {}
        for method in args.methods:
            per_seed = {}
            for seed in args.seeds:
                save_dir = out_root / env_name / method / f"seed_{seed}"
                if not (save_dir / "agent.pt").exists():
                    continue
                metrics = eval_one_seed(
                    method, env_name, env_kwargs, cfg, seed, str(save_dir),
                    attacker_names=_IN_DIST_ATTACKERS,
                )
                per_seed[seed] = metrics
            per_method_per_seed[method] = per_seed

        # Format: {attacker_label: {method_label: (mean, std)}} on mission_completion_rate.
        plot_data: dict = {att: {} for att in _IN_DIST_ATTACKERS}
        table_data: dict = {}
        for method, per_seed in per_method_per_seed.items():
            ag = aggregate_across_seeds(per_seed)
            label = _label_for(method)
            table_data[label] = {}
            for att in _IN_DIST_ATTACKERS:
                if att not in ag:
                    continue
                mcr = ag[att].get("mission_completion_rate", {"mean": 0.0, "std": 0.0})
                asr = ag[att].get("attacker_success_rate", {"mean": 0.0, "std": 0.0})
                plot_data[att][label] = (mcr["mean"], mcr["std"])
                table_data[label][att] = {
                    "mission_completion": (mcr["mean"], mcr["std"]),
                    "attacker_success": (asr["mean"], asr["std"]),
                }

        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json(table_data, tables_dir / f"standard_perf_{env_name}.json")
        plot_attacker_sweep(plot_data, plots_dir / f"standard_perf_{env_name}.pdf",
                            ylabel="Mission completion (%)",
                            title=f"Standard Performance — {env_name}")
        plot_attacker_sweep(plot_data, plots_dir / f"standard_perf_{env_name}.png",
                            ylabel="Mission completion (%)",
                            title=f"Standard Performance — {env_name}")

        # Pretty-print.
        print(f"\n--- {env_name} : mission completion (%, mean ± std) ---")
        methods = list(table_data.keys())
        header = ["Method"] + _IN_DIST_ATTACKERS
        rows = [header]
        for m in methods:
            row = [m]
            for att in _IN_DIST_ATTACKERS:
                t = table_data[m].get(att, {}).get("mission_completion", (0.0, 0.0))
                row.append(f"{t[0]:.1f} ± {t[1]:.1f}")
            rows.append(row)
        widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
        for r in rows:
            print("  " + "  ".join(c.ljust(widths[i]) for i, c in enumerate(r)))


if __name__ == "__main__":
    main()

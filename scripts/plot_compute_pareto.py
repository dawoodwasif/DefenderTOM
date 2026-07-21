"""Appendix: Compute vs. performance Pareto plot.

For each (method, env), plot training wall-time vs. attacker success
rate (on level-2 attacker). DefenderToM should appear Pareto-optimal.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, _label_for,
)
from defendertom.evaluation.plotting import plot_compute_vs_performance, save_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    for env_name in args.envs:
        points: dict[str, tuple[float, float, float]] = {}
        for method in args.methods:
            train_times = []
            asrs = []
            for seed in args.seeds:
                d = out_root / env_name / method / f"seed_{seed}"
                meta_fp = d / "meta.json"
                eval_fp = d / f"eval_{env_name}.json"
                if not meta_fp.exists() or not eval_fp.exists():
                    continue
                with open(meta_fp) as f:
                    meta = json.load(f)
                with open(eval_fp) as f:
                    ev = json.load(f)
                train_times.append(meta["train_time_s"] / 3600)
                asrs.append(ev.get("level_2", {}).get("attacker_success_rate", 0.0))
            if not train_times:
                continue
            points[_label_for(method)] = (
                float(np.mean(train_times)),
                float(np.mean(asrs)),
                float(np.std(asrs, ddof=1)) if len(asrs) > 1 else 0.0,
            )

        if not points:
            continue
        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json(points, tables_dir / f"compute_vs_perf_{env_name}.json")
        plot_compute_vs_performance(points, plots_dir / f"compute_vs_perf_{env_name}.pdf")
        plot_compute_vs_performance(points, plots_dir / f"compute_vs_perf_{env_name}.png")
        print(f"\n--- {env_name}: compute vs performance ---")
        for k, (x, y, s) in points.items():
            print(f"  {k:25s}  train {x:.2f}h  ASR {y:.1f} ± {s:.1f}")


if __name__ == "__main__":
    main()

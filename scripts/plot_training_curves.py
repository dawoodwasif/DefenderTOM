"""Appendix: Training curves with mean ± std shading across seeds.

Produces one figure per env, with one curve per method showing how
attacker success rate evolves during training (lower is better).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import add_common_args, apply_smoke_test, load_config, _label_for  # noqa: E402
from defendertom.evaluation.plotting import plot_training_curves  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    for env_name in args.envs:
        # Collect histories: {label: [history_dict_per_seed]}
        histories: dict[str, list[dict]] = {}
        for method in args.methods:
            seed_runs = []
            for seed in args.seeds:
                fp = out_root / env_name / method / f"seed_{seed}" / "history.json"
                if not fp.exists():
                    continue
                with open(fp) as f:
                    seed_runs.append(json.load(f))
            if seed_runs:
                histories[_label_for(method)] = seed_runs

        if not histories:
            print(f"[skip] no histories for {env_name}")
            continue

        plots_dir = out_root / "figures"
        plots_dir.mkdir(parents=True, exist_ok=True)
        for metric, ylabel in [
            ("attacker_succ_rate", "Attacker success rate"),
            ("defender_return", "Defender return"),
            ("deception_efficacy", "Deception efficacy"),
            ("obs_shaping_frac", "Frac. obs-shaping actions"),
        ]:
            out_pdf = plots_dir / f"training_curve_{env_name}_{metric}.pdf"
            out_png = plots_dir / f"training_curve_{env_name}_{metric}.png"
            plot_training_curves(histories, metric, out_pdf, ylabel=ylabel,
                                 title=f"{env_name}: {ylabel}")
            plot_training_curves(histories, metric, out_png, ylabel=ylabel,
                                 title=f"{env_name}: {ylabel}")
            print(f"saved {out_pdf}")


if __name__ == "__main__":
    main()

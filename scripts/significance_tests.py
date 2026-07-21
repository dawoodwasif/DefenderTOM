"""Appendix: Statistical significance of DefenderToM's improvement.

For each environment, performs a paired bootstrap test on
per-seed mean attacker success rate between DefenderToM (K=2)
and each baseline. Reports:
  - Mean difference (DefenderToM minus baseline)
  - 95% bootstrap CI of the difference
  - One-sided p-value for "DefenderToM has lower attacker success"
  - Cohen's d (paired) effect size

Saves a JSON and a forest plot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, eval_one_seed, _label_for,
)


_DEFAULT_BASELINES = ["ppo", "hierarchical_marl", "hypergame"]
_OUR_METHOD = "defender_tom_k2"
_TARGET_ATTACKER = "misspecified"


def paired_bootstrap(diff: np.ndarray, n_boot: int = 10_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    boots = np.array([
        rng.choice(diff, size=n, replace=True).mean()
        for _ in range(n_boot)
    ])
    mean = float(diff.mean())
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    # One-sided p-value: prob(bootstrap mean >= 0) under null of no benefit.
    p = float((boots >= 0).mean())
    return mean, lo, hi, p


def cohens_d_paired(diff: np.ndarray) -> float:
    if len(diff) < 2:
        return 0.0
    return float(diff.mean() / (diff.std(ddof=1) + 1e-9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--baselines", nargs="+", default=_DEFAULT_BASELINES)
    parser.add_argument("--attacker", default=_TARGET_ATTACKER)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        # Per-seed attacker success rates: {method: {seed: asr}}
        per_method: dict[str, dict[int, float]] = {}
        for m in [_OUR_METHOD] + args.baselines:
            per_method[m] = {}
            for seed in args.seeds:
                d = out_root / env_name / m / f"seed_{seed}"
                if not (d / "agent.pt").exists():
                    continue
                metrics = eval_one_seed(m, env_name, env_kwargs, cfg, seed, str(d),
                                        attacker_names=[args.attacker])
                asr = metrics.get(args.attacker, {}).get("attacker_success_rate", None)
                if asr is not None:
                    per_method[m][seed] = float(asr)

        if not per_method[_OUR_METHOD]:
            print(f"[skip] no {_OUR_METHOD} results for {env_name}")
            continue

        # Compute differences with matched seeds.
        results: dict[str, dict] = {}
        for b in args.baselines:
            common = sorted(set(per_method[_OUR_METHOD]) & set(per_method[b]))
            if not common:
                continue
            ours = np.array([per_method[_OUR_METHOD][s] for s in common])
            theirs = np.array([per_method[b][s] for s in common])
            diff = ours - theirs  # negative = DefenderToM better
            mean, lo, hi, p = paired_bootstrap(diff, n_boot=10_000, seed=42)
            results[_label_for(b)] = {
                "mean_diff": mean, "ci_lo": lo, "ci_hi": hi,
                "p_one_sided": p, "n_pairs": int(len(common)),
                "cohens_d": cohens_d_paired(diff),
                "ours_mean": float(ours.mean()), "ours_std": float(ours.std(ddof=1)) if len(ours)>1 else 0.0,
                "theirs_mean": float(theirs.mean()), "theirs_std": float(theirs.std(ddof=1)) if len(theirs)>1 else 0.0,
            }

        tables_dir = out_root / "tables"
        plots_dir = out_root / "figures"
        tables_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)
        with open(tables_dir / f"significance_{env_name}.json", "w") as f:
            json.dump({"env": env_name, "attacker": args.attacker,
                       "ours": _OUR_METHOD, "comparisons": results}, f, indent=2)

        # Forest plot.
        if results:
            fig, ax = plt.subplots(figsize=(5.5, max(2.0, 0.5 * len(results) + 1.5)))
            labels = list(results.keys())
            means = [results[l]["mean_diff"] for l in labels]
            los = [results[l]["mean_diff"] - results[l]["ci_lo"] for l in labels]
            his = [results[l]["ci_hi"] - results[l]["mean_diff"] for l in labels]
            y = np.arange(len(labels))
            ax.errorbar(means, y, xerr=[los, his], fmt="o", capsize=4,
                        color="#D62728", markersize=8,
                        markeredgecolor="black", markeredgewidth=0.5)
            ax.axvline(0, linestyle="--", color="black", linewidth=1)
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Δ Attacker success (DefenderToM − baseline), %")
            ax.set_title(f"Significance vs. baselines — {env_name}\nAttacker: {args.attacker}")
            ax.grid(True, axis="x", alpha=0.3, linestyle="--", linewidth=0.5)
            # Annotate p-values.
            for i, l in enumerate(labels):
                p = results[l]["p_one_sided"]
                ax.annotate(f"p={p:.3f}", xy=(results[l]["ci_hi"], i),
                            xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8)
            fig.savefig(plots_dir / f"significance_{env_name}.pdf", bbox_inches="tight")
            fig.savefig(plots_dir / f"significance_{env_name}.png", bbox_inches="tight")
            plt.close(fig)

        print(f"\n--- {env_name}: significance vs baselines (attacker={args.attacker}) ---")
        for l, r in results.items():
            sig = "**" if r["p_one_sided"] < 0.01 else ("*" if r["p_one_sided"] < 0.05 else "")
            print(f"  vs {l:22s}: Δ={r['mean_diff']:+5.1f}  "
                  f"95% CI [{r['ci_lo']:+5.1f}, {r['ci_hi']:+5.1f}]  "
                  f"p={r['p_one_sided']:.3f}{sig}  d={r['cohens_d']:+.2f}  n={r['n_pairs']}")


if __name__ == "__main__":
    main()

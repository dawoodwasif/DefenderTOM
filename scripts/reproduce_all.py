"""Reproduce all paper results.

Runs in three phases:
  Phase 1: Train every (method, env, seed). Long.
  Phase 2: Run main experiments (Tables 1-3, Fig 1).
  Phase 3: Run ablations (Sec 8.1-8.3) and appendix sweeps.

Use --smoke for a fast end-to-end sanity check.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))


def run(cmd: list[str]) -> int:
    print(f"\n$ {' '.join(cmd)}")
    t0 = time.time()
    rc = subprocess.call(cmd)
    elapsed = time.time() - t0
    print(f"  (exit {rc}, {elapsed:.1f}s)")
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--envs", nargs="+", default=["can_defender", "cage4"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip phase 1 (use existing checkpoints)")
    parser.add_argument("--skip-main", action="store_true",
                        help="Skip phase 2")
    parser.add_argument("--skip-ablations", action="store_true",
                        help="Skip phase 3")
    parser.add_argument("--skip-appendix", action="store_true",
                        help="Skip extended/appendix experiments")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    common = ["--out-dir", args.out_dir,
              "--seeds", *map(str, args.seeds),
              "--envs", *args.envs]
    if args.smoke:
        common.append("--smoke")
    if args.steps is not None:
        common += ["--steps", str(args.steps)]
    if args.eval_episodes is not None:
        common += ["--eval-episodes", str(args.eval_episodes)]
    if args.device is not None:
        common += ["--device", args.device]

    def script(name: str) -> list[str]:
        return [sys.executable, str(HERE / name)]

    # ---- Phase 1: train ----
    if not args.skip_train:
        print("\n========== Phase 1: Train all methods ==========")
        run(script("train_all.py") + common)

    # ---- Phase 2: main results ----
    if not args.skip_main:
        print("\n========== Phase 2: Main results ==========")
        run(script("eval_misspecification.py") + common)   # Table 1 / headline fig
        run(script("eval_standard.py") + common)           # Table 2
        run(script("eval_deception.py") + common)          # Table 3
        run(script("eval_regret_calibration.py") + common) # Figure 1

    # ---- Phase 3: ablations ----
    if not args.skip_ablations:
        print("\n========== Phase 3: Ablations ==========")
        run(script("ablation_depth.py") + common)      # 8.1
        run(script("ablation_timing.py") + common)     # 8.2
        run(script("ablation_belief_rep.py") + common) # 8.3

    # ---- Appendix experiments ----
    if not args.skip_appendix:
        print("\n========== Appendix: Extended experiments ==========")
        run(script("plot_training_curves.py") + common)
        run(script("sensitivity_thresholds.py") + common)
        run(script("sensitivity_kl_weight.py") + common)
        run(script("plot_compute_pareto.py") + common)
        run(script("cross_attacker_eval.py") + common)
        run(script("significance_tests.py") + common)
        run(script("robustness_obs_noise.py") + common)
        run(script("calibration_diagrams.py") + common)

    print("\n=== Done. ===")
    print(f"Figures: {args.out_dir}/figures/")
    print(f"Tables:  {args.out_dir}/tables/")


if __name__ == "__main__":
    main()

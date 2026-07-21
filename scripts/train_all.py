"""Train all methods across all envs and seeds.

Outputs:
  {out_dir}/{env}/{method}/seed_{s}/agent.pt
  {out_dir}/{env}/{method}/seed_{s}/history.json
  {out_dir}/{env}/{method}/seed_{s}/train.csv

This is the long-running script. Plan ~1-2 hours per (method, env, seed)
on CPU at default settings. Total: ~24-48 hours for the full 6 methods x
2 envs x 5 seeds on a single CPU machine. Use --smoke for a 5-minute
sanity run, or --steps to override total steps.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running from project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config,
    train_one_seed, DEFAULT_METHODS,
)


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
        for method in args.methods:
            for seed in args.seeds:
                save_dir = out_root / env_name / method / f"seed_{seed}"
                if (save_dir / "agent.pt").exists() and not args.smoke:
                    print(f"[skip] {env_name}/{method}/seed_{seed} already exists")
                    continue
                print(f"[train] {env_name}/{method}/seed_{seed}")
                history = train_one_seed(
                    method, env_name, env_kwargs, cfg, seed,
                    save_dir=str(save_dir),
                    total_steps=cfg["curriculum"]["total_steps"],
                )
                print(f"  done. final return = {history['defender_return'][-1]:.3f}")

    print("All training runs complete. Run scripts/eval_* to produce tables/plots.")


if __name__ == "__main__":
    main()

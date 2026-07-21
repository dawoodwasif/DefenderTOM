"""Deception efficacy: vacuity-based vs. random vs. fixed-schedule.

For each trained DefenderToM seed, we run three deployments at
evaluation time:
  - "Vacuity-based" : uses the agent's native timing rule.
  - "Random"        : at each step, with prob p_rand, sample uniformly
                      from A_obs and override the policy.
  - "Fixed schedule": every K_fix steps, deploy a random A_obs action.

Reports deception efficacy (% of A_obs actions that mislead the attacker)
under each rule. This produces Table 3 in the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config, build_agent,
)
from defendertom.envs import make_env  # noqa: E402
from defendertom.attackers import make_attacker  # noqa: E402
from defendertom.training.runner import run_episode  # noqa: E402
from defendertom.evaluation.plotting import plot_timing_ablation, save_json  # noqa: E402


class _PolicyWrapper:
    """Wraps a DefenderToM agent so that the obs-shaping decision is overridden."""

    def __init__(self, base_agent, mode: str, obs_shaping_actions: list[int],
                 p_random: float = 0.15, fixed_period: int = 8, seed: int = 0):
        self.base = base_agent
        self.mode = mode
        self.obs_shaping = obs_shaping_actions
        self.p_random = p_random
        self.fixed_period = fixed_period
        self.rng = np.random.default_rng(seed)
        self.step = 0

    def reset_episode(self):
        self.base.reset_episode()
        self.step = 0

    def act(self, obs, training=False):
        a, info = self.base.act(obs, training=False)
        if self.mode == "vacuity":
            return a, info
        elif self.mode == "random":
            if self.rng.random() < self.p_random:
                a = int(self.rng.choice(self.obs_shaping))
                info["is_obs_shaping"] = True
        elif self.mode == "fixed":
            if self.step % self.fixed_period == 0 and self.step > 0:
                a = int(self.rng.choice(self.obs_shaping))
                info["is_obs_shaping"] = True
        self.step += 1
        return a, info


def evaluate_efficacy(env, agent_wrapper, attacker_name, num_episodes, max_steps, seed):
    rng = np.random.default_rng(seed)
    effs = []
    for _ in range(num_episodes):
        attacker = make_attacker(attacker_name, env, seed=int(rng.integers(1 << 30)))
        r, _ = run_episode(env, agent_wrapper, attacker, max_steps=max_steps,
                          training=False, seed=int(rng.integers(1 << 30)))
        effs.append(r.deception_efficacy)
    return float(np.mean(effs) * 100), float(np.std(effs) * 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--method", default="defender_tom_k2",
                        help="Which DefenderToM variant to evaluate timing on")
    parser.add_argument("--attacker", default="level_2",
                        help="Attacker type for the efficacy measurement")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    out_root = Path(args.out_dir)

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)
        # Collect per-seed efficacy for each timing rule.
        per_mode: dict[str, list[float]] = {"vacuity": [], "random": [], "fixed": []}
        for seed in args.seeds:
            save_dir = out_root / env_name / args.method / f"seed_{seed}"
            if not (save_dir / "agent.pt").exists():
                continue
            env = make_env(env_name, **env_kwargs)
            agent = build_agent(args.method, env, device=cfg["experiment"]["device"], seed=seed)
            agent.load(str(save_dir / "agent.pt"))
            for mode in per_mode:
                wrapper = _PolicyWrapper(agent, mode, env.obs_shaping_actions, seed=seed * 13)
                mean, _std = evaluate_efficacy(
                    env, wrapper, args.attacker,
                    num_episodes=cfg["evaluation"]["episodes_per_attacker"],
                    max_steps=cfg["env"]["max_episode_steps"],
                    seed=seed * 101,
                )
                per_mode[mode].append(mean)

        # Aggregate across seeds (mean ± std OF the seed-means).
        labels = {"vacuity": "Vacuity (DefenderToM)", "random": "Random",
                  "fixed": "Fixed schedule"}
        agg: dict[str, tuple[float, float]] = {}
        for mode, vals in per_mode.items():
            if not vals:
                continue
            arr = np.asarray(vals)
            agg[labels[mode]] = (float(arr.mean()),
                                 float(arr.std(ddof=1) if len(arr) > 1 else 0.0))

        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json({"env": env_name, "method": args.method,
                   "attacker": args.attacker,
                   "efficacy_pct": agg,
                   "per_seed": per_mode},
                  tables_dir / f"deception_efficacy_{env_name}.json")
        plot_timing_ablation(agg, plots_dir / f"deception_efficacy_{env_name}.pdf")
        plot_timing_ablation(agg, plots_dir / f"deception_efficacy_{env_name}.png")

        print(f"\n--- {env_name} : deception efficacy (%) ---")
        for k, (m, s) in agg.items():
            print(f"  {k:30s}  {m:5.1f} ± {s:4.1f}")


if __name__ == "__main__":
    main()

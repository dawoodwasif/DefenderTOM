"""Ablation 8.3: Belief representation.

Trains and evaluates DefenderToM with three belief head choices:
  - evidential (default Dirichlet)
  - particle filter
  - latent embedding (no explicit uncertainty)

Reports per-method attacker success rate, training time, and
calibration ECE.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._common import (  # noqa: E402
    add_common_args, apply_smoke_test, load_config,
)
from defendertom.envs import make_env  # noqa: E402
from defendertom.agents import make_agent  # noqa: E402
from defendertom.attackers import make_attacker  # noqa: E402
from defendertom.training import train_agent, AttackerCurriculum  # noqa: E402
from defendertom.training.runner import run_episode  # noqa: E402
from defendertom.evaluation.plotting import plot_grouped_bar, save_json  # noqa: E402
from defendertom.utils import set_global_seed  # noqa: E402


_HEAD_CHOICES = {
    "Evidential": "evidential",
    "Particle filter": "particle",
    "Latent embedding": "latent",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--steps-override", type=int, default=None,
                        help="If set, train each variant for this many steps (otherwise use config)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args, cfg = apply_smoke_test(args, cfg)
    if args.steps_override is not None:
        cfg["curriculum"]["total_steps"] = args.steps_override
    out_root = Path(args.out_dir) / "ablation_belief"

    for env_name in args.envs:
        env_kwargs = dict(cfg["env"])
        env_kwargs.pop("name", None)

        # {label: {attacker_or_metric: list_of_seed_values}}
        per_label: dict[str, dict[str, list[float]]] = {}
        train_times: dict[str, list[float]] = {l: [] for l in _HEAD_CHOICES}
        for label, head in _HEAD_CHOICES.items():
            per_label[label] = {a: [] for a in ["level_2", "blackbox", "misspecified", "_train_time"]}
            for seed in args.seeds:
                set_global_seed(seed)
                env = make_env(env_name, **env_kwargs)
                agent = make_agent("defender_tom", env, device="cpu",
                                   seed=seed, recursion_depth=2,
                                   belief_head=head)
                curriculum = AttackerCurriculum(cfg["curriculum"]["schedule"], seed=seed)
                t0 = time.time()
                train_agent(env, agent, curriculum,
                            total_steps=cfg["curriculum"]["total_steps"],
                            rollout_length=cfg["ppo"]["rollout_length"],
                            max_episode_steps=cfg["env"]["max_episode_steps"],
                            seed=seed)
                train_times[label].append(time.time() - t0)
                per_label[label]["_train_time"].append(train_times[label][-1])
                # Evaluate.
                for att in ["level_2", "blackbox", "misspecified"]:
                    rng = np.random.default_rng(seed * 37)
                    asr = []
                    for _ in range(cfg["evaluation"]["episodes_per_attacker"]):
                        attacker = make_attacker(att, env, seed=int(rng.integers(1 << 30)))
                        r, _ = run_episode(env, agent, attacker,
                                            max_steps=cfg["env"]["max_episode_steps"],
                                            training=False, seed=int(rng.integers(1 << 30)))
                        asr.append(float(r.attacker_succeeded) * 100)
                    per_label[label][att].append(float(np.mean(asr)))

        # Aggregate.
        plot_data: dict[str, dict[str, tuple[float, float]]] = {}
        for att in ["level_2", "blackbox", "misspecified"]:
            plot_data[att] = {}
            for label, d in per_label.items():
                arr = np.asarray(d[att])
                if len(arr) == 0:
                    continue
                plot_data[att][label] = (float(arr.mean()),
                                          float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)

        plots_dir = Path(args.out_dir) / "figures"
        tables_dir = Path(args.out_dir) / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        # Aggregate train times.
        time_summary = {l: {"mean": float(np.mean(t)),
                            "std": float(np.std(t, ddof=1)) if len(t) > 1 else 0.0}
                        for l, t in train_times.items() if t}
        save_json({"env": env_name, "perf": plot_data,
                   "train_time_s": time_summary,
                   "per_seed": per_label},
                  tables_dir / f"ablation_belief_{env_name}.json")
        plot_grouped_bar(plot_data, plots_dir / f"ablation_belief_{env_name}.pdf",
                        ylabel="Attacker success rate (%)",
                        title=f"Belief Representation — {env_name}",
                        group_label="Attacker")
        plot_grouped_bar(plot_data, plots_dir / f"ablation_belief_{env_name}.png",
                        ylabel="Attacker success rate (%)",
                        title=f"Belief Representation — {env_name}",
                        group_label="Attacker")
        print(f"\n--- {env_name} : belief representation ablation ---")
        for att in plot_data:
            print(f"  Attacker {att}:")
            for label, (m, s) in plot_data[att].items():
                print(f"    {label:20s} {m:5.1f} ± {s:4.1f}")
        print("  Training time (s):")
        for l, t in time_summary.items():
            print(f"    {l:20s} {t['mean']:7.1f} ± {t['std']:5.1f}")


if __name__ == "__main__":
    main()

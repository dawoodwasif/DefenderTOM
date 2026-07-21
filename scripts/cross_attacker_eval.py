"""Appendix: Train-vs-test attacker cross-evaluation matrix.

For each (train_attacker, test_attacker) pair, train DefenderToM
on a fixed curriculum stopping at train_attacker, then evaluate on
test_attacker. Produces a heatmap showing how generalization
degrades as test attackers diverge from training.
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
from defendertom.evaluation.plotting import plot_sensitivity_heatmap, save_json  # noqa: E402
from defendertom.utils import set_global_seed  # noqa: E402


_TRAIN_ATT = ["level_0", "level_1", "level_2"]
_TEST_ATT = ["level_0", "level_1", "level_2", "blackbox", "misspecified"]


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
        # M[i, j] = ASR (mean across seeds) for train=i, test=j.
        M = np.zeros((len(_TRAIN_ATT), len(_TEST_ATT)))
        S = np.zeros_like(M)
        for i, tr in enumerate(_TRAIN_ATT):
            asr_per_test: dict[str, list[float]] = {t: [] for t in _TEST_ATT}
            for seed in args.seeds:
                set_global_seed(seed)
                env = make_env(env_name, **env_kwargs)
                agent = make_agent("defender_tom", env, device="cpu",
                                   seed=seed, recursion_depth=2)
                # Curriculum: train against only `tr` for the whole horizon.
                schedule = [{"steps": cfg["curriculum"]["total_steps"], "attacker": tr}]
                curriculum = AttackerCurriculum(schedule, seed=seed)
                train_agent(env, agent, curriculum,
                            total_steps=cfg["curriculum"]["total_steps"],
                            rollout_length=cfg["ppo"]["rollout_length"],
                            max_episode_steps=cfg["env"]["max_episode_steps"],
                            seed=seed)
                for t in _TEST_ATT:
                    rng = np.random.default_rng(seed * 67 + i * 7 + _TEST_ATT.index(t))
                    asrs = []
                    for _ in range(cfg["evaluation"]["episodes_per_attacker"]):
                        attacker = make_attacker(t, env, seed=int(rng.integers(1 << 30)))
                        r, _ = run_episode(env, agent, attacker,
                                           max_steps=cfg["env"]["max_episode_steps"],
                                           training=False, seed=int(rng.integers(1 << 30)))
                        asrs.append(float(r.attacker_succeeded) * 100)
                    asr_per_test[t].append(float(np.mean(asrs)))
            for j, t in enumerate(_TEST_ATT):
                if asr_per_test[t]:
                    M[i, j] = float(np.mean(asr_per_test[t]))
                    S[i, j] = float(np.std(asr_per_test[t], ddof=1)) if len(asr_per_test[t]) > 1 else 0.0

        plots_dir = out_root / "figures"
        tables_dir = out_root / "tables"
        plots_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        save_json({"env": env_name, "train_axis": _TRAIN_ATT, "test_axis": _TEST_ATT,
                   "mean": M.tolist(), "std": S.tolist()},
                  tables_dir / f"cross_eval_{env_name}.json")
        # Heatmap.
        plot_sensitivity_heatmap(M, x_vals=_TEST_ATT, y_vals=_TRAIN_ATT,
                                 out_path=plots_dir / f"cross_eval_{env_name}.pdf",
                                 x_label="Test attacker",
                                 y_label="Train attacker",
                                 title=f"Attacker success (%) — {env_name}")
        plot_sensitivity_heatmap(M, x_vals=_TEST_ATT, y_vals=_TRAIN_ATT,
                                 out_path=plots_dir / f"cross_eval_{env_name}.png",
                                 x_label="Test attacker",
                                 y_label="Train attacker",
                                 title=f"Attacker success (%) — {env_name}")
        print(f"\n--- {env_name}: cross-attacker matrix ---")
        print("  test ->", "   ".join(_TEST_ATT))
        for i, tr in enumerate(_TRAIN_ATT):
            print(f"  train={tr:10s} :", "   ".join(f"{M[i, j]:5.1f}" for j in range(len(_TEST_ATT))))


if __name__ == "__main__":
    main()

"""Quick ordering check for the new baselines + new env (not a paper run)."""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scripts._common import load_config, build_agent, _label_for
from defendertom.envs import make_env
from defendertom.training import train_agent, AttackerCurriculum
from defendertom.evaluation import evaluate_against_attackers
from defendertom.utils import set_global_seed

STEPS = 4000
SEEDS = [0, 1]
EPS = 40
METHODS = ["hypergame", "static_honeypot", "reactive_mtd", "bayesian_stackelberg",
           "defender_tom_k1", "defender_tom_k2", "defender_tom_k3"]
ATT = ["level_2", "misspecified"]
ENVS = {
    "can_defender": dict(num_ecus=8, max_episode_steps=200, mission_length=500, reward_shaping=True),
    "ics_grid": dict(num_nodes=10, num_critical=3, max_episode_steps=200, reward_shaping=True),
    "cage4": dict(num_subnets=3, hosts_per_subnet=3, max_episode_steps=200,
                  use_surrogate=True, reward_shaping=True),
}
cfg = load_config(None); cfg["experiment"]["device"] = "cpu"

for env_name, ekw in ENVS.items():
    print(f"\n==== {env_name} ({STEPS} steps, {len(SEEDS)} seeds) ====")
    print(f"{'method':<22}{'asr(level_2)':>14}{'asr(misspec)':>14}{'cover%':>9}{'t2def':>8}")
    for method in METHODS:
        asr2, asrm, cov, ttd = [], [], [], []
        for s in SEEDS:
            set_global_seed(s)
            env = make_env(env_name, **ekw)
            agent = build_agent(method, env, device="cpu", seed=s,
                                entropy_coef=cfg["ppo"]["entropy_coef"],
                                method_kwargs=cfg.get("defender_tom", {}) if method.startswith("defender_tom") else {})
            cur = AttackerCurriculum(cfg["curriculum"]["schedule"], seed=s)
            train_agent(env, agent, cur, total_steps=STEPS,
                        rollout_length=cfg["ppo"]["rollout_length"],
                        max_episode_steps=ekw["max_episode_steps"], seed=s)
            m = evaluate_against_attackers(env, agent, ATT, num_episodes=EPS,
                                           max_episode_steps=ekw["max_episode_steps"],
                                           seed=s * 31337, verbose=False)
            asr2.append(m["level_2"].attacker_success_rate)
            asrm.append(m["misspecified"].attacker_success_rate)
            cov.append(m["level_2"].safety_coverage)
            ttd.append(m["level_2"].mean_time_to_defense)
        print(f"{_label_for(method):<22}{np.mean(asr2):>14.1f}{np.mean(asrm):>14.1f}"
              f"{np.mean(cov):>9.1f}{np.mean(ttd):>8.1f}")

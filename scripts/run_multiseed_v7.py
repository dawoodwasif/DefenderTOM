"""Multi-seed evaluation + ablations + sensitivity sweeps for the v7 fixes.

Produces a self-contained, paper-ready set of tables and figures (mean +/- std
across seeds; std shown as shaded bands on line plots and error bars on bar
charts) under a dedicated output directory (default: results_multiseed_v7/).

Phases
------
  A. Main comparison   : all 6 methods x N seeds -> per-attacker attacker
                         success / mission completion / return, headline
                         misspecification, depth (K) sweep, training curves.
  B. Belief ablation   : DefenderToM(K=2) with evidential vs particle vs
                         latent belief heads.
  C. Sensitivity sweeps: anticipation_unit and deception_bias_strength swept
                         at evaluation time on the trained K=2 checkpoints
                         (both only change inference-time deception, so no
                         retraining is needed).

Everything is checkpoint-cached, so the run is resumable: re-invoking skips
already-trained checkpoints and already-computed eval JSONs.

Usage
-----
python scripts/run_multiseed_v7.py --out-dir results_multiseed_v7 \
       --seeds 20 --steps 5000 --main-eps 30 --ablation-seeds 12 \
       --sens-seeds 12 --sens-eps 20
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts._common import load_config, build_agent, _label_for  # noqa: E402
from defendertom.envs import make_env  # noqa: E402
from defendertom.training import train_agent, AttackerCurriculum  # noqa: E402
from defendertom.evaluation import evaluate_against_attackers  # noqa: E402
from defendertom.utils import set_global_seed  # noqa: E402
from defendertom.evaluation.plotting import (  # noqa: E402
    plot_grouped_bar, plot_training_curves, save_json, PALETTE,
)

ENV = "can_defender"
METHODS = ["ppo", "hierarchical_marl", "hypergame",
           "defender_tom_k1", "defender_tom_k2", "defender_tom_k3"]
IN_DIST = ["level_0", "level_1", "level_2", "blackbox"]
ALL_ATT = IN_DIST + ["misspecified"]
METRIC_SPEC = [
    ("attacker_success_rate", "Attacker success (%)", "lower"),
    ("mission_completion_rate", "Mission completion (%)", "higher"),
    ("mean_defender_return", "Defender return", "higher"),
    ("deception_efficacy", "Deception efficacy (%)", "higher"),
]


# ----------------------------------------------------------------------- utils
def make_agent_for(method, env, cfg, seed, belief_head, overrides):
    mk = dict(cfg.get("defender_tom", {}))
    if overrides:
        mk.update(overrides)
    return build_agent(method, env, device="cpu", seed=seed, belief_head=belief_head,
                       entropy_coef=cfg["ppo"]["entropy_coef"],
                       method_kwargs=mk if method.startswith("defender_tom") else {})


def train_ckpt(method, env_kwargs, cfg, seed, steps, save_dir,
               belief_head="evidential", overrides=None):
    save_dir = Path(save_dir)
    ck = save_dir / "agent.pt"
    hist_path = save_dir / "history.json"
    if ck.exists() and hist_path.exists():
        with open(hist_path) as f:
            return json.load(f)
    set_global_seed(seed)
    env = make_env(ENV, **env_kwargs)
    agent = make_agent_for(method, env, cfg, seed, belief_head, overrides)
    cur = AttackerCurriculum(cfg["curriculum"]["schedule"], seed=seed)
    hist = train_agent(env, agent, cur, total_steps=steps,
                       rollout_length=cfg["ppo"]["rollout_length"],
                       max_episode_steps=env_kwargs["max_episode_steps"], seed=seed)
    save_dir.mkdir(parents=True, exist_ok=True)
    agent.save(str(ck))
    with open(hist_path, "w") as f:
        json.dump(hist, f, default=float)
    return hist


def eval_ckpt(method, env_kwargs, cfg, seed, ckpt_dir, attackers, episodes,
              belief_head="evidential", overrides=None, eval_overrides=None,
              cache_name="eval.json"):
    cache = Path(ckpt_dir) / cache_name
    if cache.exists():
        with open(cache) as f:
            return json.load(f)
    env = make_env(ENV, **env_kwargs)
    agent = make_agent_for(method, env, cfg, seed, belief_head, overrides)
    agent.load(str(Path(ckpt_dir) / "agent.pt"))
    if eval_overrides:
        for k, v in eval_overrides.items():
            setattr(agent, k, v)
    metrics = evaluate_against_attackers(env, agent, attackers, num_episodes=episodes,
                                         max_episode_steps=env_kwargs["max_episode_steps"],
                                         seed=seed * 31337, verbose=False)
    out = {n: asdict(m) for n, m in metrics.items()}
    with open(cache, "w") as f:
        json.dump(out, f, indent=2)
    return out


def _seed_series(per_seed, attackers, metric):
    """Per-seed mean of `metric` over `attackers`. Returns array over seeds."""
    vals = []
    for d in per_seed:
        xs = [d[a][metric] for a in attackers if a in d and metric in d[a]]
        if xs:
            vals.append(float(np.mean(xs)))
    return np.array(vals, dtype=float)


def _ms(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def line_shaded(x, series, out_path, xlabel, ylabel, title=None, xticks=None,
                integer_x=False):
    """series: {label: (means, stds)}; std drawn as shaded band."""
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    x = np.asarray(x, dtype=float)
    for label, (m, s) in series.items():
        m = np.asarray(m, dtype=float)
        s = np.asarray(s, dtype=float)
        color = PALETTE.get(label, None)
        ax.plot(x, m, marker="o", markersize=5, label=label, color=color, linewidth=1.8)
        ax.fill_between(x, m - s, m + s, alpha=0.20, color=color, linewidth=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xticks is not None:
        ax.set_xticks(xticks)
    elif integer_x:
        ax.set_xticks(sorted(set(int(v) for v in x)))
    if title:
        ax.set_title(title)
    ax.legend(loc="best", frameon=False, ncol=1)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


# ------------------------------------------------------------------ main phases
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="results_multiseed_v7")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--main-eps", type=int, default=30)
    p.add_argument("--ablation-seeds", type=int, default=12)
    p.add_argument("--sens-seeds", type=int, default=12)
    p.add_argument("--sens-eps", type=int, default=20)
    p.add_argument("--phases", default="ABC", help="Subset of phases to run, e.g. 'A' or 'AB'.")
    args = p.parse_args()

    cfg = load_config(None)
    cfg["experiment"]["device"] = "cpu"
    cfg["curriculum"]["total_steps"] = args.steps
    env_kwargs = dict(cfg["env"])
    env_kwargs.pop("name", None)

    out = Path(args.out_dir)
    tdir = out / "tables"
    fdir = out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))
    t0 = time.time()

    # =================================================================== PHASE A
    per_method_eval: dict[str, list] = {}
    per_method_hist: dict[str, list] = {}
    if "A" in args.phases:
        print(f"\n=== PHASE A: main comparison ({args.seeds} seeds, {args.steps} steps) ===")
        for method in METHODS:
            label = _label_for(method)
            evs, hists = [], []
            for seed in seeds:
                sd = out / ENV / method / f"seed_{seed}"
                hists.append(train_ckpt(method, env_kwargs, cfg, seed, args.steps, sd))
                evs.append(eval_ckpt(method, env_kwargs, cfg, seed, sd, ALL_ATT, args.main_eps))
            per_method_eval[label] = evs
            per_method_hist[label] = hists
            asr_m, asr_s = _ms(_seed_series(evs, IN_DIST, "attacker_success_rate"))
            print(f"  {label:<22} in-dist attacker success = {asr_m:5.1f} +/- {asr_s:4.1f}")

        _phase_a_outputs(per_method_eval, per_method_hist, tdir, fdir, args)

    # =================================================================== PHASE B
    if "B" in args.phases:
        print(f"\n=== PHASE B: belief-representation ablation "
              f"(DefenderToM K=2, {args.ablation_seeds} seeds) ===")
        try:
            _phase_b(cfg, env_kwargs, args, out, tdir, fdir)
        except Exception:
            print("[phase B failed]\n" + traceback.format_exc())

    # =================================================================== PHASE C
    if "C" in args.phases:
        print(f"\n=== PHASE C: sensitivity sweeps "
              f"(eval-only on K=2 ckpts, {args.sens_seeds} seeds) ===")
        try:
            _phase_c(cfg, env_kwargs, args, out, tdir, fdir)
        except Exception:
            print("[phase C failed]\n" + traceback.format_exc())

    print(f"\nAll done in {(time.time()-t0)/60:.1f} min.")
    print(f"Tables  -> {tdir}")
    print(f"Figures -> {fdir}")


def _phase_a_outputs(per_method_eval, per_method_hist, tdir, fdir, args):
    labels = [_label_for(m) for m in METHODS]

    # ---- per-attacker bars (mean +/- std across seeds) ----
    asr_by_att = {a: {} for a in IN_DIST}
    mc_by_att = {a: {} for a in IN_DIST}
    for label in labels:
        evs = per_method_eval[label]
        for a in IN_DIST:
            asr_by_att[a][label] = _ms([d[a]["attacker_success_rate"] for d in evs])
            mc_by_att[a][label] = _ms([d[a]["mission_completion_rate"] for d in evs])
    plot_grouped_bar(asr_by_att, fdir / "main_attacker_success.png",
                     ylabel="Attacker success rate (%)", group_label="Attacker type",
                     title=f"Attacker success (mean +/- std, {args.seeds} seeds)")
    plot_grouped_bar(mc_by_att, fdir / "main_mission_completion.png",
                     ylabel="Mission completion (%)", group_label="Attacker type",
                     title=f"Mission completion (mean +/- std, {args.seeds} seeds)")

    # ---- headline misspecification bar ----
    headline = {label: _ms([d["misspecified"]["attacker_success_rate"]
                            for d in per_method_eval[label]]) for label in labels}
    plot_grouped_bar({ENV: headline}, fdir / "headline_misspecification.png",
                     ylabel="Attacker success rate (%)", group_label="Environment",
                     title=f"Robustness under misspecification ({args.seeds} seeds)")
    save_json({ENV: headline}, tdir / "headline_misspecification.json")

    # ---- depth (K) sweep, shaded std, one line per attacker ----
    k_labels = {1: "DefenderToM (K=1)", 2: "DefenderToM (K=2)", 3: "DefenderToM (K=3)"}
    depth_asr = {a: ([], []) for a in ALL_ATT}
    depth_mc = {a: ([], []) for a in ALL_ATT}
    for K in (1, 2, 3):
        evs = per_method_eval[k_labels[K]]
        for a in ALL_ATT:
            m, s = _ms([d[a]["attacker_success_rate"] for d in evs])
            depth_asr[a][0].append(m); depth_asr[a][1].append(s)
            m, s = _ms([d[a]["mission_completion_rate"] for d in evs])
            depth_mc[a][0].append(m); depth_mc[a][1].append(s)
    line_shaded([1, 2, 3], depth_asr, fdir / "depth_attacker_success.png",
                xlabel="Recursion depth K", ylabel="Attacker success rate (%)",
                title="Depth ablation (mean +/- std)", integer_x=True)
    line_shaded([1, 2, 3], depth_mc, fdir / "depth_mission_completion.png",
                xlabel="Recursion depth K", ylabel="Mission completion (%)",
                title="Depth ablation (mean +/- std)", integer_x=True)

    # ---- training curves, shaded std across seeds ----
    plot_training_curves(per_method_hist, "defender_return",
                         fdir / "training_defender_return.png",
                         ylabel="Defender return", title="Training curves (mean +/- std)")
    plot_training_curves(per_method_hist, "attacker_succ_rate",
                         fdir / "training_attacker_success.png",
                         ylabel="Attacker success (fraction)",
                         title="Training curves (mean +/- std)")

    # ---- comprehensive summary table (mean +/- std) ----
    summary = {}
    for label in labels:
        evs = per_method_eval[label]
        row = {}
        for key, _, _ in METRIC_SPEC:
            row[f"{key}__in_dist"] = _ms(_seed_series(evs, IN_DIST, key))
            row[f"{key}__misspecified"] = _ms([d["misspecified"][key] for d in evs])
        summary[label] = row
    save_json(summary, tdir / "summary_all_metrics.json")
    with open(tdir / "summary_all_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        header = ["method"]
        for _, human, better in METRIC_SPEC:
            header += [f"{human} in-dist ({better})", f"{human} misspecified ({better})"]
        w.writerow(header)
        for label in labels:
            line = [label]
            for key, _, _ in METRIC_SPEC:
                mi, si = summary[label][f"{key}__in_dist"]
                mm, sm = summary[label][f"{key}__misspecified"]
                line += [f"{mi:.2f}+/-{si:.2f}", f"{mm:.2f}+/-{sm:.2f}"]
            w.writerow(line)
    save_json({"attacker_success_by_depth": {a: depth_asr[a] for a in ALL_ATT},
               "mission_completion_by_depth": {a: depth_mc[a] for a in ALL_ATT}},
              tdir / "depth_ablation.json")


def _phase_b(cfg, env_kwargs, args, out, tdir, fdir):
    heads = [("Evidential", "evidential"), ("Particle filter", "particle"),
             ("Latent embedding", "latent")]
    seeds = list(range(args.ablation_seeds))
    agg = {}
    for head_label, head in heads:
        evs = []
        for seed in seeds:
            if head == "evidential":
                sd = out / ENV / "defender_tom_k2" / f"seed_{seed}"  # reuse phase-A ckpt
                if not (sd / "agent.pt").exists():
                    train_ckpt("defender_tom_k2", env_kwargs, cfg, seed, args.steps, sd)
            else:
                sd = out / "ablation_belief" / head / f"seed_{seed}"
                train_ckpt("defender_tom_k2", env_kwargs, cfg, seed, args.steps, sd,
                           belief_head=head)
            evs.append(eval_ckpt("defender_tom_k2", env_kwargs, cfg, seed, sd, ALL_ATT,
                                 args.main_eps, belief_head=head,
                                 cache_name=f"eval_belief_{head}.json"))
        agg[head_label] = {
            "attacker_success_in_dist": _ms(_seed_series(evs, IN_DIST, "attacker_success_rate")),
            "mission_completion_in_dist": _ms(_seed_series(evs, IN_DIST, "mission_completion_rate")),
            "attacker_success_misspecified": _ms([d["misspecified"]["attacker_success_rate"] for d in evs]),
        }
        print(f"  {head_label:<18} in-dist attacker success = "
              f"{agg[head_label]['attacker_success_in_dist'][0]:5.1f}")
    save_json(agg, tdir / "ablation_belief.json")
    # Grouped bar: attacker success (in-dist + misspecified) per belief head.
    bar = {"In-distribution": {h: agg[h]["attacker_success_in_dist"] for h in agg},
           "Misspecified": {h: agg[h]["attacker_success_misspecified"] for h in agg}}
    plot_grouped_bar(bar, fdir / "ablation_belief.png",
                     ylabel="Attacker success rate (%)", group_label="Attacker regime",
                     title=f"Belief-head ablation (K=2, {args.ablation_seeds} seeds)")


def _phase_c(cfg, env_kwargs, args, out, tdir, fdir):
    seeds = list(range(args.sens_seeds))
    sens_att = ["level_2", "misspecified"]
    sweeps = [
        ("anticipation_unit", [0.0, 0.03, 0.06, 0.09, 0.12], "Anticipation unit (episode fraction)"),
        ("deception_bias_strength", [2.0, 4.0, 8.0, 12.0, 16.0], "Deception bias strength"),
    ]
    all_json = {}
    for attr, values, xlabel in sweeps:
        series = {a: ([], []) for a in sens_att}
        for val in values:
            evs = []
            for seed in seeds:
                sd = out / ENV / "defender_tom_k2" / f"seed_{seed}"
                if not (sd / "agent.pt").exists():
                    train_ckpt("defender_tom_k2", env_kwargs, cfg, seed, args.steps, sd)
                evs.append(eval_ckpt("defender_tom_k2", env_kwargs, cfg, seed, sd, sens_att,
                                     args.sens_eps, eval_overrides={attr: val},
                                     cache_name=f"eval_{attr}_{val}.json"))
            for a in sens_att:
                m, s = _ms([d[a]["attacker_success_rate"] for d in evs])
                series[a][0].append(m); series[a][1].append(s)
        all_json[attr] = {"values": values, "series": series}
        line_shaded(values, {f"{a}": series[a] for a in sens_att},
                    fdir / f"sensitivity_{attr}.png", xlabel=xlabel,
                    ylabel="Attacker success rate (%)",
                    title=f"Sensitivity: {attr} (K=2, {args.sens_seeds} seeds)")
        print(f"  swept {attr}: {values}")
    save_json(all_json, tdir / "sensitivity.json")


if __name__ == "__main__":
    main()

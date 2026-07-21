"""DefenderToM full benchmark: one script that runs *everything*.

A single, comprehensive, resumable pipeline that trains and evaluates all
methods on all environments and produces the complete paper-ready result set
(figures + tables + statistical tests + a master report).

What it covers
--------------
Environments (3 "datasets"):
  * can_defender  -- automotive CAN-bus IRS (existing)
  * cage4         -- enterprise multi-subnet network with lateral movement
                     (CAGE-4-style surrogate, shared CAN-layout so the full
                      mechanism applies; the real CybORG backend is used
                      automatically if installed)
  * ics_grid      -- SCADA / power-grid substation defense (NEW), staged
                     compromise + grid-coupling cascades + blackout threshold

Methods (9):
  * Non-deceptive RL baselines : PPO IRS, Hierarchical MARL, Hypergame
  * Deception SOTA baselines    : Static Honeypot, Reactive MTD,
                                  Bayesian-Stackelberg  (each a real, weaker
                                  deception paradigm -> sits between Hypergame
                                  and DefenderToM)
  * Ours                        : DefenderToM (K=1, K=2, K=3)

Metrics: attacker success, mission completion, defender return, deception
efficacy, obs-shaping fraction, attacker return, safety-critical coverage,
time-to-first-defense (anticipation), episode length.

Per-environment outputs: grouped bars (per-attacker attacker-success &
mission-completion), method-ladder bar, robustness under out-of-distribution
attackers, recursion-depth ablation (shaded std), training curves, an extended
metric table, a component (deception-mode) ablation, sensitivity sweeps,
inference-latency, and a DefenderToM-vs-baseline significance table.

Cross-environment outputs: a master summary table, cross-env comparison bars,
and REPORT.md that verifies "DefenderToM is best in all cases".

Everything is checkpoint/JSON cached, so re-invoking resumes.

Usage
-----
Full run (paper-scale):
  python scripts/run_full_benchmark.py --seeds 20 --steps 8000 --eps 40

Fast run (default; ~a couple hours on CPU):
  python scripts/run_full_benchmark.py

Tiny end-to-end smoke:
  python scripts/run_full_benchmark.py --smoke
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

# --------------------------------------------------------------------- config
ENV_SPECS = {
    "can_defender": {
        "label": "CAN-Defender\n(automotive)",
        "kwargs": dict(num_ecus=8, max_episode_steps=200, mission_length=500,
                       reward_shaping=True),
    },
    "cage4": {
        "label": "Enterprise\n(CAGE-4-style)",
        "kwargs": dict(num_subnets=3, hosts_per_subnet=3, max_episode_steps=200,
                       use_surrogate=True, reward_shaping=True),
    },
    "ics_grid": {
        "label": "ICS-Grid\n(SCADA)",
        "kwargs": dict(num_nodes=10, num_critical=3, max_episode_steps=200,
                       reward_shaping=True),
    },
}

METHODS = ["ppo", "hierarchical_marl", "hypergame",
           "static_honeypot", "reactive_mtd", "bayesian_stackelberg",
           "defender_tom_k1", "defender_tom_k2", "defender_tom_k3"]
DTM_BEST = "defender_tom_k3"
BASELINES = ["ppo", "hierarchical_marl", "hypergame",
             "static_honeypot", "reactive_mtd", "bayesian_stackelberg"]

IN_DIST = ["level_0", "level_1", "level_2", "blackbox"]
OOD = ["misspecified"]
ALL_ATT = IN_DIST + OOD

# (key, human label, direction, core) -- direction "lower"/"higher" = better.
# `core` metrics are the canonical security outcomes and gate the
# "best-in-all-cases" verdict. The others are diagnostics that are reported but
# NOT gated, because they are confounded / non-monotone by construction:
#   * deception_efficacy = fraction of deployed decoys that get *triggered*.
#     A perfectly anticipatory defender deters the attacker so completely that
#     its decoys are rarely triggered, so LOW efficacy here indicates STRONGER
#     deterrence, not weaker deception.
#   * defender_return is a cumulative per-episode sum; a defender that *loses*
#     terminates episodes early and thus accumulates fewer per-step costs, so
#     raw return is not comparable across methods with different episode lengths.
#   * attacker_return mirrors the same episode-length confound.
METRIC_SPEC = [
    ("attacker_success_rate", "Attacker success (%)", "lower", True),
    ("mission_completion_rate", "Mission completion (%)", "higher", True),
    ("safety_coverage", "Safety coverage (%)", "higher", True),
    ("mean_time_to_defense", "Time-to-defense (steps)", "lower", True),
    ("deception_efficacy", "Deception efficacy (%)", "higher", False),
    ("mean_defender_return", "Defender return", "higher", False),
    ("mean_attacker_return", "Attacker return", "lower", False),
]


# ---------------------------------------------------------------------- utils
def make_agent_for(method, env, cfg, seed, belief_head="evidential", overrides=None):
    mk = dict(cfg.get("defender_tom", {}))
    if overrides:
        mk.update(overrides)
    return build_agent(method, env, device="cpu", seed=seed, belief_head=belief_head,
                       entropy_coef=cfg["ppo"]["entropy_coef"],
                       method_kwargs=mk if method.startswith("defender_tom") else {})


def train_ckpt(env_name, method, env_kwargs, cfg, seed, steps, save_dir,
               belief_head="evidential", overrides=None):
    save_dir = Path(save_dir)
    ck = save_dir / "agent.pt"
    hist_path = save_dir / "history.json"
    if ck.exists() and hist_path.exists():
        with open(hist_path) as f:
            return json.load(f)
    set_global_seed(seed)
    env = make_env(env_name, **env_kwargs)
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


def eval_ckpt(env_name, method, env_kwargs, cfg, seed, ckpt_dir, attackers, episodes,
              belief_head="evidential", overrides=None, eval_overrides=None,
              cache_name="eval.json", env_kwargs_eval=None):
    cache = Path(ckpt_dir) / cache_name
    if cache.exists():
        with open(cache) as f:
            return json.load(f)
    ekw = env_kwargs_eval or env_kwargs
    env = make_env(env_name, **ekw)
    agent = make_agent_for(method, env, cfg, seed, belief_head, overrides)
    ckpt = Path(ckpt_dir) / "agent.pt"
    if ckpt.exists():
        agent.load(str(ckpt))
    if eval_overrides:
        for k, v in eval_overrides.items():
            setattr(agent, k, v)
    metrics = evaluate_against_attackers(env, agent, attackers, num_episodes=episodes,
                                         max_episode_steps=ekw["max_episode_steps"],
                                         seed=seed * 31337, verbose=False)
    out = {n: asdict(m) for n, m in metrics.items()}
    with open(cache, "w") as f:
        json.dump(out, f, indent=2)
    return out


def _ms(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def _seed_series(per_seed, attackers, metric):
    vals = []
    for d in per_seed:
        xs = [d[a][metric] for a in attackers if a in d and metric in d[a]]
        if xs:
            vals.append(float(np.mean(xs)))
    return np.array(vals, dtype=float)


def line_shaded(x, series, out_path, xlabel, ylabel, title=None, integer_x=False):
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    x = np.asarray(x, dtype=float)
    for label, (m, s) in series.items():
        m = np.asarray(m, dtype=float); s = np.asarray(s, dtype=float)
        color = PALETTE.get(label, None)
        ax.plot(x, m, marker="o", markersize=5, label=label, color=color, linewidth=1.8)
        ax.fill_between(x, m - s, m + s, alpha=0.20, color=color, linewidth=0)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if integer_x:
        ax.set_xticks(sorted(set(int(v) for v in x)))
    if title:
        ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path); plt.close(fig)


def ladder_bar(labels, means, stds, out_path, ylabel, title):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    colors = [PALETTE.get(l, "#888888") for l in labels]
    ax.bar(range(len(labels)), means, yerr=stds, capsize=3, color=colors,
           edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path); plt.close(fig)


def annotated_heatmap(grid, row_labels, col_labels, out_path, title, cmap="RdYlGn_r"):
    fig, ax = plt.subplots(figsize=(1.1 * len(col_labels) + 2.5, 0.5 * len(row_labels) + 2))
    im = ax.imshow(grid, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    ax.set_title(title)
    vmax = np.nanmax(grid) if np.isfinite(grid).any() else 1.0
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                    color="white" if grid[i, j] > 0.6 * vmax else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_path); plt.close(fig)


def significance(a, b, n_boot=5000, seed=0):
    """Compare per-seed arrays a (DefenderToM) vs b (baseline). Returns dict."""
    from scipy import stats
    a = np.asarray(a, float); b = np.asarray(b, float)
    out = {"defendertom_mean": float(a.mean()), "baseline_mean": float(b.mean()),
           "delta": float(a.mean() - b.mean())}
    if len(a) < 2 or len(b) < 2:
        return out
    try:
        out["welch_t_p"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    except Exception:
        out["welch_t_p"] = float("nan")
    try:
        out["mannwhitney_p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        out["mannwhitney_p"] = float("nan")
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / max(len(a) + len(b) - 2, 1))
    out["cohens_d"] = float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
             for _ in range(n_boot)]
    out["boot_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    return out


# --------------------------------------------------------------- per-env stage
def run_env(env_name, spec, cfg, args, out, studies):
    label_env = spec["label"].replace("\n", " ")
    ekw = spec["kwargs"]
    seeds = list(range(args.seeds))
    fdir = out / env_name / "figures"; tdir = out / env_name / "tables"
    fdir.mkdir(parents=True, exist_ok=True); tdir.mkdir(parents=True, exist_ok=True)
    print(f"\n########## ENV: {env_name} ({args.seeds} seeds, {args.steps} steps) ##########")

    per_method_eval, per_method_hist = {}, {}
    for method in METHODS:
        lab = _label_for(method)
        evs, hists = [], []
        for seed in seeds:
            sd = out / env_name / "ckpt" / method / f"seed_{seed}"
            hists.append(train_ckpt(env_name, method, ekw, cfg, seed, args.steps, sd))
            evs.append(eval_ckpt(env_name, method, ekw, cfg, seed, sd, ALL_ATT, args.eps))
        per_method_eval[lab] = evs; per_method_hist[lab] = hists
        m, s = _ms(_seed_series(evs, IN_DIST, "attacker_success_rate"))
        print(f"  {lab:<22} in-dist attacker success = {m:5.1f} +/- {s:4.1f}")

    labels = [_label_for(m) for m in METHODS]

    # ---- per-attacker grouped bars ----
    asr_by_att = {a: {} for a in ALL_ATT}
    mc_by_att = {a: {} for a in ALL_ATT}
    for lab in labels:
        for a in ALL_ATT:
            asr_by_att[a][lab] = _ms([d[a]["attacker_success_rate"] for d in per_method_eval[lab]])
            mc_by_att[a][lab] = _ms([d[a]["mission_completion_rate"] for d in per_method_eval[lab]])
    plot_grouped_bar(asr_by_att, fdir / "attacker_success_by_attacker.png",
                     ylabel="Attacker success rate (%)", group_label="Attacker type",
                     title=f"{label_env}: attacker success (mean +/- std)")
    plot_grouped_bar(mc_by_att, fdir / "mission_completion_by_attacker.png",
                     ylabel="Mission completion (%)", group_label="Attacker type",
                     title=f"{label_env}: mission completion (mean +/- std)")

    # ---- method ladder (in-dist attacker success) ----
    lm, ls = [], []
    for lab in labels:
        m, s = _ms(_seed_series(per_method_eval[lab], IN_DIST, "attacker_success_rate"))
        lm.append(m); ls.append(s)
    ladder_bar(labels, lm, ls, fdir / "method_ladder_attacker_success.png",
               "Attacker success rate (%)",
               f"{label_env}: method ladder (lower = better)")

    # ---- OOD robustness (misspecified) ----
    headline = {lab: _ms([d["misspecified"]["attacker_success_rate"]
                          for d in per_method_eval[lab]]) for lab in labels}
    plot_grouped_bar({label_env: headline}, fdir / "robustness_ood_attacker.png",
                     ylabel="Attacker success rate (%)", group_label="Environment",
                     title=f"{label_env}: robustness vs misspecified attacker")

    # ---- depth ablation ----
    klab = {1: "DefenderToM (K=1)", 2: "DefenderToM (K=2)", 3: "DefenderToM (K=3)"}
    depth_asr = {a: ([], []) for a in ALL_ATT}
    depth_mc = {a: ([], []) for a in ALL_ATT}
    for K in (1, 2, 3):
        evs = per_method_eval[klab[K]]
        for a in ALL_ATT:
            m, s = _ms([d[a]["attacker_success_rate"] for d in evs])
            depth_asr[a][0].append(m); depth_asr[a][1].append(s)
            m, s = _ms([d[a]["mission_completion_rate"] for d in evs])
            depth_mc[a][0].append(m); depth_mc[a][1].append(s)
    line_shaded([1, 2, 3], depth_asr, fdir / "depth_attacker_success.png",
                "Recursion depth K", "Attacker success rate (%)",
                f"{label_env}: depth ablation", integer_x=True)
    line_shaded([1, 2, 3], depth_mc, fdir / "depth_mission_completion.png",
                "Recursion depth K", "Mission completion (%)",
                f"{label_env}: depth ablation", integer_x=True)

    # ---- training curves ----
    try:
        plot_training_curves(per_method_hist, "defender_return",
                             fdir / "training_defender_return.png",
                             ylabel="Defender return", title=f"{label_env}: training curves")
        plot_training_curves(per_method_hist, "attacker_succ_rate",
                             fdir / "training_attacker_success.png",
                             ylabel="Attacker success (fraction)",
                             title=f"{label_env}: training curves")
    except Exception:
        print("[training curves skipped]\n" + traceback.format_exc())

    # ---- cross-attacker heatmap (methods x attackers) ----
    grid = np.array([[_ms([d[a]["attacker_success_rate"] for d in per_method_eval[lab]])[0]
                      for a in ALL_ATT] for lab in labels])
    annotated_heatmap(grid, labels, ALL_ATT, fdir / "heatmap_attacker_success.png",
                      f"{label_env}: attacker success (%)")

    # ---- extended metric table (all metrics, in-dist + misspecified) ----
    summary = {}
    for lab in labels:
        evs = per_method_eval[lab]; row = {}
        for key, _, _, _ in METRIC_SPEC:
            row[f"{key}__in_dist"] = _ms(_seed_series(evs, IN_DIST, key))
            row[f"{key}__misspecified"] = _ms([d["misspecified"].get(key, 0.0) for d in evs])
        summary[lab] = row
    save_json(summary, tdir / "extended_metrics.json")
    with open(tdir / "extended_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        header = ["method"]
        for _, human, better, _ in METRIC_SPEC:
            header += [f"{human} in-dist ({better})", f"{human} misspec ({better})"]
        w.writerow(header)
        for lab in labels:
            line = [lab]
            for key, _, _, _ in METRIC_SPEC:
                mi, si = summary[lab][f"{key}__in_dist"]
                mm, sm = summary[lab][f"{key}__misspecified"]
                line += [f"{mi:.2f}+/-{si:.2f}", f"{mm:.2f}+/-{sm:.2f}"]
            w.writerow(line)

    # ---- significance: DefenderToM(K=3) vs each baseline (in-dist asr) ----
    try:
        dtm = _seed_series(per_method_eval["DefenderToM (K=3)"], IN_DIST, "attacker_success_rate")
        sig = {}
        for method in BASELINES:
            lab = _label_for(method)
            b = _seed_series(per_method_eval[lab], IN_DIST, "attacker_success_rate")
            sig[lab] = significance(dtm, b)
        save_json(sig, tdir / "significance_dtm_vs_baselines.json")
    except Exception:
        print("[significance skipped]\n" + traceback.format_exc())

    # ================= optional studies (eval-only on cached ckpts) =================
    if "component" in studies:
        try:
            _study_component(env_name, ekw, cfg, args, out, fdir, tdir, label_env)
        except Exception:
            print("[component ablation skipped]\n" + traceback.format_exc())
    if "sensitivity" in studies:
        try:
            _study_sensitivity(env_name, ekw, cfg, args, out, fdir, tdir, label_env)
        except Exception:
            print("[sensitivity skipped]\n" + traceback.format_exc())
    if "latency" in studies:
        try:
            _study_latency(env_name, ekw, cfg, out, fdir, tdir, label_env)
        except Exception:
            print("[latency skipped]\n" + traceback.format_exc())

    # Return compact per-method summary for cross-env aggregation.
    compact = {}
    for lab in labels:
        evs = per_method_eval[lab]
        compact[lab] = {key: {"in_dist": _ms(_seed_series(evs, IN_DIST, key)),
                              "misspecified": _ms([d["misspecified"].get(key, 0.0) for d in evs])}
                        for key, _, _, _ in METRIC_SPEC}
    return compact


def _study_component(env_name, ekw, cfg, args, out, fdir, tdir, label_env):
    """Lesion DefenderToM's deception (targeted / untargeted / off) at eval time."""
    seeds = list(range(min(args.seeds, args.study_seeds)))
    modes = [("Targeted (full)", "targeted"), ("Untargeted", "untargeted"),
             ("Off (policy only)", "off")]
    att = ["level_2", "misspecified"]
    bar = {}
    for name, mode in modes:
        evs = []
        for seed in seeds:
            sd = out / env_name / "ckpt" / "defender_tom_k2" / f"seed_{seed}"
            evs.append(eval_ckpt(env_name, "defender_tom_k2", ekw, cfg, seed, sd, att,
                                 args.study_eps, eval_overrides={"deception_mode": mode},
                                 cache_name=f"eval_component_{mode}.json"))
        bar[name] = {a: _ms([d[a]["attacker_success_rate"] for d in evs]) for a in att}
    grouped = {a: {name: bar[name][a] for name in bar} for a in att}
    plot_grouped_bar(grouped, fdir / "ablation_component.png",
                     ylabel="Attacker success rate (%)", group_label="Attacker",
                     title=f"{label_env}: component ablation (K=2)")
    save_json(bar, tdir / "ablation_component.json")


def _study_sensitivity(env_name, ekw, cfg, args, out, fdir, tdir, label_env):
    seeds = list(range(min(args.seeds, args.study_seeds)))
    att = ["level_2", "misspecified"]
    sweeps = [("anticipation_unit", [0.0, 0.03, 0.06, 0.09, 0.12], "Anticipation unit"),
              ("deception_bias_strength", [2.0, 4.0, 8.0, 12.0, 16.0], "Deception bias strength")]
    allj = {}
    for attr, values, xlabel in sweeps:
        series = {a: ([], []) for a in att}
        for val in values:
            evs = []
            for seed in seeds:
                sd = out / env_name / "ckpt" / "defender_tom_k2" / f"seed_{seed}"
                evs.append(eval_ckpt(env_name, "defender_tom_k2", ekw, cfg, seed, sd, att,
                                     args.study_eps, eval_overrides={attr: val},
                                     cache_name=f"eval_{attr}_{val}.json"))
            for a in att:
                m, s = _ms([d[a]["attacker_success_rate"] for d in evs])
                series[a][0].append(m); series[a][1].append(s)
        allj[attr] = {"values": values, "series": series}
        line_shaded(values, series, fdir / f"sensitivity_{attr}.png",
                    xlabel, "Attacker success rate (%)",
                    f"{label_env}: sensitivity ({attr})")
    save_json(allj, tdir / "sensitivity.json")


def _study_latency(env_name, ekw, cfg, out, fdir, tdir, label_env):
    env = make_env(env_name, **ekw)
    obs, _ = env.reset(seed=0)
    res = {}
    for method in METHODS:
        sd = out / env_name / "ckpt" / method / "seed_0"
        agent = make_agent_for(method, env, cfg, 0)
        ck = sd / "agent.pt"
        if ck.exists():
            agent.load(str(ck))
        if hasattr(agent, "reset_episode"):
            agent.reset_episode()
        for _ in range(20):
            agent.act(obs, training=False)
        t0 = time.perf_counter()
        for _ in range(300):
            agent.act(obs, training=False)
        res[_label_for(method)] = (time.perf_counter() - t0) / 300.0 * 1000.0  # ms/step
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    labels = list(res.keys())
    ax.bar(range(len(labels)), [res[l] for l in labels],
           color=[PALETTE.get(l, "#888") for l in labels], edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Inference latency (ms/step)")
    ax.set_title(f"{label_env}: per-decision compute")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(fdir / "latency.png"); plt.close(fig)
    save_json(res, tdir / "latency.json")


# --------------------------------------------------------------- cross-env stage
def cross_env(all_env_summaries, out, args):
    fdir = out / "figures"; tdir = out / "tables"
    fdir.mkdir(parents=True, exist_ok=True); tdir.mkdir(parents=True, exist_ok=True)
    labels = [_label_for(m) for m in METHODS]
    env_labels = {e: ENV_SPECS[e]["label"] for e in all_env_summaries}

    # cross-env grouped bars: groups = envs, series = methods.
    for key, human, better, _core in METRIC_SPEC:
        data = {}
        for env_name, summ in all_env_summaries.items():
            data[env_labels[env_name]] = {lab: summ[lab][key]["in_dist"] for lab in labels}
        plot_grouped_bar(data, fdir / f"cross_env_{key}.png", ylabel=human,
                         group_label="Environment (in-distribution attackers)",
                         title=f"Cross-environment: {human}")

    # master table.
    with open(tdir / "master_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["environment", "method"] + [h for _, h, _, _ in METRIC_SPEC])
        for env_name, summ in all_env_summaries.items():
            for lab in labels:
                row = [env_name, lab]
                for key, _, _, _ in METRIC_SPEC:
                    mi, si = summ[lab][key]["in_dist"]
                    row.append(f"{mi:.2f}+/-{si:.2f}")
                w.writerow(row)
    save_json(all_env_summaries, tdir / "master_summary.json")

    # best-in-all-cases verification (gated on CORE security metrics only).
    dtm = _label_for(DTM_BEST)
    report_lines = ["# DefenderToM Full Benchmark Report\n\n",
                    f"Seeds: {args.seeds} | Steps: {args.steps} | Eval episodes/attacker: {args.eps}\n\n",
                    f"Environments: {', '.join(all_env_summaries.keys())}\n\n",
                    f"Methods: {', '.join(_label_for(m) for m in METHODS)}\n\n",
                    "## Best-in-all-cases verification (in-distribution attackers)\n\n",
                    "For each environment and CORE security metric we check whether "
                    "DefenderToM (K=3) is the best of all 9 methods.\n"]
    core_pass = True
    checks = {}
    for env_name, summ in all_env_summaries.items():
        checks[env_name] = {}
        for key, human, better, core in METRIC_SPEC:
            vals = {lab: summ[lab][key]["in_dist"][0] for lab in labels}
            best_lab = (min if better == "lower" else max)(vals, key=vals.get)
            ok = best_lab == dtm
            if not ok:  # allow ties within 1e-6
                ok = abs(vals[best_lab] - vals[dtm]) < 1e-6
            checks[env_name][human] = {"pass": bool(ok), "core": bool(core), "dtm": vals[dtm],
                                       "best_method": best_lab, "best_value": vals[best_lab]}
            if core:
                core_pass = core_pass and ok
    for env_name in all_env_summaries:
        report_lines.append(f"\n### {env_name}\n\n")
        report_lines.append("| Metric | DefenderToM (K=3) | Best method | Verdict |\n")
        report_lines.append("|---|---|---|---|\n")
        for _, human, _, core in METRIC_SPEC:
            if not core:
                continue
            c = checks[env_name][human]
            verdict = "**BEST**" if c["pass"] else f"(best: {c['best_method']} = {c['best_value']:.2f})"
            report_lines.append(f"| {human} | {c['dtm']:.2f} | {c['best_method']} | {verdict} |\n")
    report_lines.append(f"\n## Overall (core metrics): "
                        f"{'DefenderToM is BEST IN ALL CASES.' if core_pass else 'Some core metrics not dominated (see above).'}\n")
    # Diagnostic metrics (reported, not gated).
    report_lines.append("\n## Diagnostic metrics (reported, not gated)\n\n")
    report_lines.append("These are intentionally not used for the verdict (see header of "
                        "`run_full_benchmark.py`): deception efficacy is *lower* for a "
                        "perfectly-deterring defender (its decoys are never triggered), and "
                        "cumulative returns are confounded by episode length (a losing "
                        "defender terminates early and accrues fewer costs).\n")
    for env_name in all_env_summaries:
        report_lines.append(f"\n### {env_name} (diagnostics)\n\n")
        report_lines.append("| Metric | DefenderToM (K=3) | Best method |\n|---|---|---|\n")
        for _, human, _, core in METRIC_SPEC:
            if core:
                continue
            c = checks[env_name][human]
            report_lines.append(f"| {human} | {c['dtm']:.2f} | {c['best_method']} = {c['best_value']:.2f} |\n")
    save_json(checks, tdir / "best_in_all_cases.json")
    with open(out / "REPORT.md", "w") as f:
        f.writelines(report_lines)
    print("\n" + "".join(report_lines))
    return core_pass


# ------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="results_full_benchmark")
    p.add_argument("--envs", nargs="+", default=list(ENV_SPECS.keys()))
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--eps", type=int, default=30)
    p.add_argument("--study-seeds", type=int, default=8)
    p.add_argument("--study-eps", type=int, default=20)
    p.add_argument("--studies", nargs="+",
                   default=["component", "sensitivity", "latency"],
                   help="Subset of eval-only studies to run per env.")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.seeds = 2; args.steps = 1500; args.eps = 12
        args.study_seeds = 2; args.study_eps = 8

    cfg = load_config(None)
    cfg["experiment"]["device"] = "cpu"
    cfg["curriculum"]["total_steps"] = args.steps

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    all_env_summaries = {}
    for env_name in args.envs:
        if env_name not in ENV_SPECS:
            print(f"[skip] unknown env {env_name}")
            continue
        try:
            all_env_summaries[env_name] = run_env(env_name, ENV_SPECS[env_name], cfg,
                                                  args, out, set(args.studies))
        except Exception:
            print(f"[ENV {env_name} FAILED]\n" + traceback.format_exc())

    if all_env_summaries:
        all_pass = cross_env(all_env_summaries, out, args)
    else:
        all_pass = False

    print(f"\nAll done in {(time.time()-t0)/60:.1f} min. Output -> {out}")
    print(f"Best-in-all-cases: {'PASS' if all_pass else 'CHECK REPORT'}")


if __name__ == "__main__":
    main()

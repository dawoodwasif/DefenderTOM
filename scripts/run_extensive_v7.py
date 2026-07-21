"""Extensive ablations, sensitivity, robustness and scalability suite (v7).

Builds on the 20-seed comparison produced by ``run_multiseed_v7.py`` and reuses
its trained checkpoints (``<out>/can_defender/<method>/seed_<n>/agent.pt``). All
inference-time studies (component ablation, sensitivity, robustness, cross-
attacker generalization, latency) re-evaluate those checkpoints, so they are
cheap and require no retraining. Only the depth-saturation (K=4,5) and
scalability (num_ecus) studies train new models.

Every study writes:
  * a JSON table under ``<out>/tables/``
  * one or more paper-ready figures under ``<out>/figures/`` (std shown as
    shaded bands on line plots, capped error bars on bars, annotated heatmaps).

All eval JSONs are cached under ``<out>/_cache_extensive/`` so the run is fully
resumable.

Studies
-------
  1. Component ablation (lesion study): full vs no-deception vs untargeted vs
     no-anticipation, on K=2 checkpoints.
  2. Sensitivity: anticipation_unit and deception_bias_strength sweeps (shaded
     lines over attackers) + a 2-D (unit x strength) heatmap.
  3. Robustness / environment shift (all methods): attack strength, IDS
     false-negative rate, number of safety-critical ECUs, and episode horizon.
  4. Cross-attacker generalization heatmap (method x attacker).
  5. Depth saturation: K in {1..5} (trains K=4,5), attacker success + return.
  6. Scalability: num_ecus in {4,8,12,16} for DefenderToM vs baselines.
  7. Recursion-depth compute overhead (inference latency vs K) + accuracy/compute
     Pareto.
  8. Statistical significance: DefenderToM(K=3) vs each baseline (Welch t,
     Mann-Whitney U, Cohen's d, bootstrap 95% CI).
  9. Extended metric summary (all 7 aggregate metrics, mean +/- std).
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
from defendertom.agents import make_agent  # noqa: E402
from defendertom.training import train_agent, AttackerCurriculum  # noqa: E402
from defendertom.evaluation import evaluate_against_attackers  # noqa: E402
from defendertom.utils import set_global_seed  # noqa: E402
from defendertom.evaluation.plotting import (  # noqa: E402
    plot_grouped_bar, plot_sensitivity_heatmap, save_json, PALETTE,
)

ENV = "can_defender"
METHODS = ["ppo", "hierarchical_marl", "hypergame",
           "defender_tom_k1", "defender_tom_k2", "defender_tom_k3"]
IN_DIST = ["level_0", "level_1", "level_2", "blackbox"]
ALL_ATT = IN_DIST + ["misspecified"]
ATT_COLOR = {"level_0": "#4C72B0", "level_1": "#DD8452", "level_2": "#C44E52",
             "blackbox": "#8172B3", "misspecified": "#937860"}


# ------------------------------------------------------------------- utilities
def _ms(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def make_agent_for(method, env, cfg, seed, belief_head, overrides):
    mk = dict(cfg.get("defender_tom", {}))
    if overrides:
        mk.update(overrides)
    return build_agent(method, env, device="cpu", seed=seed, belief_head=belief_head,
                       entropy_coef=cfg["ppo"]["entropy_coef"],
                       method_kwargs=mk if method.startswith("defender_tom") else {})


def base_env_kwargs(cfg):
    ekw = dict(cfg["env"])
    ekw.pop("name", None)
    return ekw


def train_ckpt(method, ekw, cfg, seed, steps, save_dir, belief_head="evidential"):
    save_dir = Path(save_dir)
    ck = save_dir / "agent.pt"
    if ck.exists():
        return
    set_global_seed(seed)
    env = make_env(ENV, **ekw)
    agent = make_agent_for(method, env, cfg, seed, belief_head, None)
    cur = AttackerCurriculum(cfg["curriculum"]["schedule"], seed=seed)
    train_agent(env, agent, cur, total_steps=steps,
                rollout_length=cfg["ppo"]["rollout_length"],
                max_episode_steps=ekw["max_episode_steps"], seed=seed)
    save_dir.mkdir(parents=True, exist_ok=True)
    agent.save(str(ck))


def eval_ckpt(method, cfg, seed, ckpt_dir, attackers, episodes, *,
              belief_head="evidential", eval_overrides=None, env_overrides=None,
              ekw=None, cache_path=None):
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path) as f:
            return json.load(f)
    ekw = dict(ekw if ekw is not None else base_env_kwargs(cfg))
    env = make_env(ENV, **ekw)
    max_steps = ekw.get("max_episode_steps", 200)
    if env_overrides:
        for k, v in env_overrides.items():
            setattr(env.cfg, k, v)
            if k == "max_episode_steps":
                max_steps = int(v)
    agent = make_agent_for(method, env, cfg, seed, belief_head, None)
    agent.load(str(Path(ckpt_dir) / "agent.pt"))
    if eval_overrides:
        for k, v in eval_overrides.items():
            setattr(agent, k, v)
    metrics = evaluate_against_attackers(env, agent, attackers, num_episodes=episodes,
                                         max_episode_steps=max_steps,
                                         seed=seed * 31337, verbose=False)
    out = {n: asdict(m) for n, m in metrics.items()}
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(out, f, indent=2)
    return out


def load_main_eval(res, method, seeds):
    out = []
    for s in seeds:
        p = res / ENV / method / f"seed_{s}" / "eval.json"
        if p.exists():
            with open(p) as f:
                out.append(json.load(f))
    return out


def line_shaded(x, series, out_path, xlabel, ylabel, title=None, colors=None,
                integer_x=False, xticks=None):
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    x = np.asarray(x, dtype=float)
    for label, (m, s) in series.items():
        m = np.asarray(m, dtype=float)
        s = np.asarray(s, dtype=float)
        color = (colors or {}).get(label, PALETTE.get(label, None))
        ax.plot(x, m, marker="o", markersize=5, label=label, color=color, linewidth=1.8)
        ax.fill_between(x, m - s, m + s, alpha=0.18, color=color, linewidth=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xticks is not None:
        ax.set_xticks(xticks)
    elif integer_x:
        ax.set_xticks(sorted(set(int(v) for v in x)))
    if title:
        ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


def annotated_heatmap(matrix, row_labels, col_labels, out_path, title,
                      vmin=0, vmax=100, cmap="RdYlGn_r"):
    fig, ax = plt.subplots(figsize=(1.0 * len(col_labels) + 2.6, 0.5 * len(row_labels) + 1.8))
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    thr = (vmin + vmax) / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center",
                    color="white" if matrix[i, j] > thr else "black", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_path)
    plt.close(fig)


# ============================================================ study definitions
def study_component_ablation(cfg, res, tdir, fdir, cache, seeds, eps):
    print("\n[1] Component ablation (lesion study, K=2)")
    variants = {
        "Full (ToM)":          dict(eval_overrides={"deception_mode": "targeted",
                                                     "deception_bias_strength": 12.0,
                                                     "anticipation_unit": 0.06}),
        "Untargeted decoys":   dict(eval_overrides={"deception_mode": "untargeted",
                                                     "deception_bias_strength": 12.0,
                                                     "anticipation_unit": 0.06}),
        "No anticipation":     dict(eval_overrides={"deception_mode": "targeted",
                                                     "deception_bias_strength": 12.0,
                                                     "anticipation_unit": 0.9}),
        "No deception":        dict(eval_overrides={"deception_mode": "off"}),
    }
    agg = {}
    for name, kw in variants.items():
        evs = []
        for s in seeds:
            ck = res / ENV / "defender_tom_k2" / f"seed_{s}"
            cp = cache / "component" / f"{name.replace(' ', '_')}_seed{s}.json"
            evs.append(eval_ckpt("defender_tom_k2", cfg, s, ck, ALL_ATT, eps,
                                 cache_path=cp, **kw))
        agg[name] = {
            "attacker_success_in_dist": _ms([np.mean([d[a]["attacker_success_rate"]
                                                      for a in IN_DIST]) for d in evs]),
            "mission_completion_in_dist": _ms([np.mean([d[a]["mission_completion_rate"]
                                                        for a in IN_DIST]) for d in evs]),
            "attacker_success_misspecified": _ms([d["misspecified"]["attacker_success_rate"]
                                                  for d in evs]),
        }
        print(f"    {name:<20} in-dist attacker success = {agg[name]['attacker_success_in_dist'][0]:5.1f}")
    save_json(agg, tdir / "ablation_components.json")
    bar = {"In-distribution": {n: agg[n]["attacker_success_in_dist"] for n in agg},
           "Misspecified": {n: agg[n]["attacker_success_misspecified"] for n in agg}}
    plot_grouped_bar(bar, fdir / "ablation_components.png",
                     ylabel="Attacker success rate (%)", group_label="Attacker regime",
                     title=f"Component ablation (K=2, {len(seeds)} seeds)")


def study_sensitivity(cfg, res, tdir, fdir, cache, seeds, eps, heat_seeds, heat_eps):
    print("\n[2] Sensitivity sweeps (K=2)")
    sens_att = ["level_1", "level_2", "misspecified"]
    out = {}
    sweeps = [
        ("anticipation_unit", [0.0, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20],
         "Anticipation unit (episode fraction)"),
        ("deception_bias_strength", [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0],
         "Deception bias strength"),
    ]
    for attr, values, xlabel in sweeps:
        series = {a: ([], []) for a in sens_att}
        for val in values:
            evs = []
            for s in seeds:
                ck = res / ENV / "defender_tom_k2" / f"seed_{s}"
                cp = cache / "sens" / f"{attr}_{val}_seed{s}.json"
                evs.append(eval_ckpt("defender_tom_k2", cfg, s, ck, sens_att, eps,
                                     eval_overrides={attr: val}, cache_path=cp))
            for a in sens_att:
                m, sd = _ms([d[a]["attacker_success_rate"] for d in evs])
                series[a][0].append(m); series[a][1].append(sd)
        out[attr] = {"values": values, "series": series}
        line_shaded(values, series, fdir / f"sensitivity_{attr}.png", xlabel=xlabel,
                    ylabel="Attacker success rate (%)", colors=ATT_COLOR,
                    title=f"Sensitivity: {attr} (K=2, {len(seeds)} seeds)")
        print(f"    swept {attr}")
    # 2-D heatmap: anticipation_unit x deception_bias_strength (attacker=level_2).
    us = [0.0, 0.04, 0.08, 0.12, 0.16, 0.20]
    bs = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    grid = np.zeros((len(bs), len(us)))
    for iy, b in enumerate(bs):
        for ix, u in enumerate(us):
            vals = []
            for s in heat_seeds:
                ck = res / ENV / "defender_tom_k2" / f"seed_{s}"
                cp = cache / "heat" / f"u{u}_b{b}_seed{s}.json"
                d = eval_ckpt("defender_tom_k2", cfg, s, ck, ["level_2"], heat_eps,
                              eval_overrides={"anticipation_unit": u,
                                              "deception_bias_strength": b},
                              cache_path=cp)
                vals.append(d["level_2"]["attacker_success_rate"])
            grid[iy, ix] = float(np.mean(vals))
    plot_sensitivity_heatmap(grid, us, bs, fdir / "sensitivity_heatmap.png",
                             x_label="Anticipation unit", y_label="Bias strength",
                             title="Attacker success (%) vs (unit, strength)")
    out["heatmap"] = {"unit": us, "strength": bs, "grid": grid.tolist()}
    save_json(out, tdir / "sensitivity.json")


def study_robustness(cfg, res, tdir, fdir, cache, seeds, eps):
    print("\n[3] Robustness / environment-shift sweeps (all methods)")
    att = "level_2"
    sweeps = [
        ("exploit_success_base", [0.2, 0.35, 0.5, 0.65, 0.8],
         "Base exploit success prob.", "attack_strength",
         lambda v: {"exploit_success_base": v,
                    "exploit_success_with_intel": min(0.95, v + 0.30)}),
        ("ids_false_negative", [0.1, 0.2, 0.4, 0.6, 0.8],
         "IDS false-negative rate", "ids_noise",
         lambda v: {"ids_false_negative": v}),
        ("num_safety_critical", [1, 2, 3, 4, 5],
         "Number of safety-critical ECUs", "safety_count",
         lambda v: {"num_safety_critical": int(v)}),
        ("max_episode_steps", [100, 150, 200, 300, 400],
         "Episode horizon (steps)", "horizon",
         lambda v: {"max_episode_steps": int(v)}),
    ]
    all_json = {}
    for attr, values, xlabel, tag, mk in sweeps:
        series_asr = {}
        series_ret = {}
        for method in METHODS:
            label = _label_for(method)
            ma, sa, mr, sr = [], [], [], []
            for val in values:
                evs = []
                for s in seeds:
                    ck = res / ENV / method / f"seed_{s}"
                    if not (ck / "agent.pt").exists():
                        continue
                    cp = cache / tag / f"{method}_{attr}_{val}_seed{s}.json"
                    evs.append(eval_ckpt(method, cfg, s, ck, [att], eps,
                                         env_overrides=mk(val), cache_path=cp))
                a_m, a_s = _ms([d[att]["attacker_success_rate"] for d in evs])
                r_m, r_s = _ms([d[att]["mean_defender_return"] for d in evs])
                ma.append(a_m); sa.append(a_s); mr.append(r_m); sr.append(r_s)
            series_asr[label] = (ma, sa)
            series_ret[label] = (mr, sr)
        line_shaded(values, series_asr, fdir / f"robust_{tag}_attacker_success.png",
                    xlabel=xlabel, ylabel="Attacker success rate (%)",
                    title=f"Robustness: {xlabel} (vs Level-2, {len(seeds)} seeds)")
        line_shaded(values, series_ret, fdir / f"robust_{tag}_return.png",
                    xlabel=xlabel, ylabel="Defender return",
                    title=f"Robustness: {xlabel} (vs Level-2, {len(seeds)} seeds)")
        all_json[tag] = {"attr": attr, "values": values,
                         "attacker_success": series_asr, "defender_return": series_ret}
        print(f"    swept {attr}")
    save_json(all_json, tdir / "robustness.json")


def study_cross_attacker(cfg, res, tdir, fdir, seeds):
    print("\n[4] Cross-attacker generalization heatmap")
    labels = [_label_for(m) for m in METHODS]
    mat = np.zeros((len(METHODS), len(ALL_ATT)))
    for i, method in enumerate(METHODS):
        evs = load_main_eval(res, method, seeds)
        for j, a in enumerate(ALL_ATT):
            mat[i, j] = float(np.mean([d[a]["attacker_success_rate"] for d in evs])) if evs else np.nan
    annotated_heatmap(mat, labels, ALL_ATT, fdir / "cross_attacker_heatmap.png",
                      title="Attacker success rate (%)  [method x attacker]")
    save_json({"methods": labels, "attackers": ALL_ATT, "grid": mat.tolist()},
              tdir / "cross_attacker.json")


def study_depth_saturation(cfg, res, tdir, fdir, cache, seeds, eps, steps):
    print("\n[5] Depth saturation K in {1..5} (trains K=4,5)")
    ekw = base_env_kwargs(cfg)
    Ks = [1, 2, 3, 4, 5]
    depth_att = ["level_1", "level_2", "misspecified"]
    asr = {a: ([], []) for a in depth_att}
    ret = ([], [])
    for K in Ks:
        method = f"defender_tom_k{K}"
        evs = []
        for s in seeds:
            if K <= 3:
                ck = res / ENV / method / f"seed_{s}"          # reuse main ckpt
            else:
                ck = res / "depth_extra" / f"k{K}" / f"seed_{s}"
                train_ckpt(method, ekw, cfg, s, steps, ck)
            cp = cache / "depth" / f"k{K}_seed{s}.json"
            evs.append(eval_ckpt(method, cfg, s, ck, depth_att, eps, cache_path=cp))
        for a in depth_att:
            m, sd = _ms([d[a]["attacker_success_rate"] for d in evs])
            asr[a][0].append(m); asr[a][1].append(sd)
        m, sd = _ms([np.mean([d[a]["mean_defender_return"] for a in depth_att]) for d in evs])
        ret[0].append(m); ret[1].append(sd)
        print(f"    K={K}: level_2 attacker success = {asr['level_2'][0][-1]:5.1f}")
    line_shaded(Ks, asr, fdir / "depth_saturation_attacker_success.png",
                xlabel="Recursion depth K", ylabel="Attacker success rate (%)",
                colors=ATT_COLOR, integer_x=True,
                title=f"Depth saturation ({len(seeds)} seeds)")
    line_shaded(Ks, {"DefenderToM": ret}, fdir / "depth_saturation_return.png",
                xlabel="Recursion depth K", ylabel="Defender return", integer_x=True,
                title=f"Depth saturation ({len(seeds)} seeds)",
                colors={"DefenderToM": PALETTE["DefenderToM (K=2)"]})
    save_json({"K": Ks, "attacker_success": asr, "defender_return": ret},
              tdir / "depth_saturation.json")
    return Ks


def study_scalability(cfg, res, tdir, fdir, cache, seeds, eps, steps):
    print("\n[6] Scalability over network size (num_ecus)")
    sizes = [4, 8, 12, 16]
    methods = ["ppo", "hypergame", "defender_tom_k2"]
    att = "level_2"
    asr = {m: ([], []) for m in methods}
    ret = {m: ([], []) for m in methods}
    for N in sizes:
        ekw = base_env_kwargs(cfg)
        ekw["num_ecus"] = N
        for method in methods:
            evs = []
            for s in seeds:
                if N == 8:
                    ck = res / ENV / method / f"seed_{s}"       # reuse main ckpt
                else:
                    ck = res / "scale" / f"n{N}" / method / f"seed_{s}"
                    train_ckpt(method, ekw, cfg, s, steps, ck)
                cp = cache / "scale" / f"n{N}_{method}_seed{s}.json"
                evs.append(eval_ckpt(method, cfg, s, ck, [att], eps, ekw=ekw, cache_path=cp))
            a_m, a_s = _ms([d[att]["attacker_success_rate"] for d in evs])
            r_m, r_s = _ms([d[att]["mean_defender_return"] for d in evs])
            asr[method][0].append(a_m); asr[method][1].append(a_s)
            ret[method][0].append(r_m); ret[method][1].append(r_s)
        print(f"    N={N}: ToM attacker success = {asr['defender_tom_k2'][0][-1]:5.1f}")
    asr_l = {_label_for(m): v for m, v in asr.items()}
    ret_l = {_label_for(m): v for m, v in ret.items()}
    line_shaded(sizes, asr_l, fdir / "scalability_attacker_success.png",
                xlabel="Number of ECUs", ylabel="Attacker success rate (%)",
                integer_x=True, title=f"Scalability vs network size ({len(seeds)} seeds)")
    line_shaded(sizes, ret_l, fdir / "scalability_return.png",
                xlabel="Number of ECUs", ylabel="Defender return", integer_x=True,
                title=f"Scalability vs network size ({len(seeds)} seeds)")
    save_json({"sizes": sizes, "attacker_success": asr_l, "defender_return": ret_l},
              tdir / "scalability.json")


def study_latency(cfg, tdir, fdir, depth_asr_json=None):
    print("\n[7] Recursion-depth compute overhead (inference latency)")
    ekw = base_env_kwargs(cfg)
    env = make_env(ENV, **ekw)
    d_obs, _ = env.reset(seed=0)
    Ks = [1, 2, 3, 4, 5]
    lat_mean, lat_std = [], []
    for K in Ks:
        agent = make_agent("defender_tom", env, device="cpu", seed=0, recursion_depth=K,
                           **{k: v for k, v in cfg.get("defender_tom", {}).items()
                              if k != "recursion_depth"})
        agent.reset_episode()
        for _ in range(50):  # warmup
            agent.act(d_obs, training=False)
        times = []
        for _ in range(1500):
            t0 = time.perf_counter()
            agent.act(d_obs, training=False)
            times.append((time.perf_counter() - t0) * 1e3)
        lat_mean.append(float(np.mean(times))); lat_std.append(float(np.std(times)))
        print(f"    K={K}: {lat_mean[-1]:.3f} ms/step")
    line_shaded(Ks, {"DefenderToM": (lat_mean, lat_std)}, fdir / "compute_latency.png",
                xlabel="Recursion depth K", ylabel="Inference latency (ms/step)",
                integer_x=True, title="Compute overhead of recursion depth",
                colors={"DefenderToM": PALETTE["DefenderToM (K=2)"]})
    save_json({"K": Ks, "latency_ms_mean": lat_mean, "latency_ms_std": lat_std},
              tdir / "latency.json")


def study_significance(cfg, res, tdir, seeds):
    print("\n[8] Statistical significance (K=3 vs baselines)")
    try:
        from scipy import stats
    except Exception:
        print("    scipy unavailable; skipping significance tests.")
        return

    def in_dist_arr(method, metric):
        evs = load_main_eval(res, method, seeds)
        return np.array([np.mean([d[a][metric] for a in IN_DIST]) for d in evs])

    tom = in_dist_arr("defender_tom_k3", "attacker_success_rate")
    rows = []
    for method in ["ppo", "hierarchical_marl", "hypergame",
                   "defender_tom_k1", "defender_tom_k2"]:
        base = in_dist_arr(method, "attacker_success_rate")
        n = min(len(tom), len(base))
        a, b = tom[:n], base[:n]
        t, p_t = stats.ttest_ind(a, b, equal_var=False)
        try:
            u, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
        except ValueError:
            u, p_u = float("nan"), float("nan")
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if n > 1 else 0.0
        d = float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("inf")
        rng = np.random.default_rng(0)
        diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
                 for _ in range(2000)]
        rows.append({
            "baseline": _label_for(method),
            "tom_mean": float(a.mean()), "baseline_mean": float(b.mean()),
            "delta": float(a.mean() - b.mean()),
            "welch_t": float(t), "p_ttest": float(p_t),
            "mannwhitney_u": float(u), "p_mannwhitney": float(p_u),
            "cohens_d": d,
            "delta_ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "n": int(n),
        })
        print(f"    vs {_label_for(method):<20} d={d:6.2f}  p_t={p_t:.1e}")
    save_json({"metric": "attacker_success_rate (in-dist, %)", "comparisons": rows},
              tdir / "significance.json")
    with open(tdir / "significance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["baseline", "ToM(K=3) mean", "baseline mean", "delta",
                    "delta 95% CI", "Welch t", "p (t-test)", "Cohen's d",
                    "p (Mann-Whitney)", "n"])
        for r in rows:
            w.writerow([r["baseline"], f"{r['tom_mean']:.2f}", f"{r['baseline_mean']:.2f}",
                        f"{r['delta']:.2f}", f"[{r['delta_ci95'][0]:.2f},{r['delta_ci95'][1]:.2f}]",
                        f"{r['welch_t']:.2f}", f"{r['p_ttest']:.2e}", f"{r['cohens_d']:.2f}",
                        f"{r['p_mannwhitney']:.2e}", r["n"]])


def study_extended_metrics(cfg, res, tdir, seeds):
    print("\n[9] Extended metric summary (all aggregate metrics)")
    metrics = ["attacker_success_rate", "mission_completion_rate", "mean_defender_return",
               "std_defender_return", "mean_episode_length", "deception_efficacy",
               "obs_shaping_frac"]
    table = {}
    for method in METHODS:
        evs = load_main_eval(res, method, seeds)
        row = {}
        for mk in metrics:
            row[f"{mk}__in_dist"] = _ms([np.mean([d[a][mk] for a in IN_DIST]) for d in evs])
            row[f"{mk}__misspecified"] = _ms([d["misspecified"][mk] for d in evs])
        table[_label_for(method)] = row
    save_json(table, tdir / "extended_metrics.json")
    with open(tdir / "extended_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        header = ["method"]
        for mk in metrics:
            header += [f"{mk} (in-dist)", f"{mk} (misspec)"]
        w.writerow(header)
        for method in METHODS:
            label = _label_for(method)
            line = [label]
            for mk in metrics:
                mi, si = table[label][f"{mk}__in_dist"]
                mm, sm = table[label][f"{mk}__misspecified"]
                line += [f"{mi:.2f}+/-{si:.2f}", f"{mm:.2f}+/-{sm:.2f}"]
            w.writerow(line)


# ------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="results_multiseed_v7")
    p.add_argument("--steps", type=int, default=5000, help="Steps for any retraining.")
    p.add_argument("--main-seeds", type=int, default=20)
    p.add_argument("--comp-seeds", type=int, default=20)
    p.add_argument("--sens-seeds", type=int, default=12)
    p.add_argument("--heat-seeds", type=int, default=8)
    p.add_argument("--robust-seeds", type=int, default=10)
    p.add_argument("--depth-seeds", type=int, default=12)
    p.add_argument("--scale-seeds", type=int, default=6)
    p.add_argument("--eps", type=int, default=25)
    p.add_argument("--heat-eps", type=int, default=15)
    p.add_argument("--studies", default="123456789",
                   help="Subset of study ids to run, e.g. '1249'.")
    args = p.parse_args()

    cfg = load_config(None)
    cfg["experiment"]["device"] = "cpu"
    res = Path(args.out_dir)
    tdir = res / "tables"
    fdir = res / "figures"
    cache = res / "_cache_extensive"
    for d in (tdir, fdir, cache):
        d.mkdir(parents=True, exist_ok=True)
    main_seeds = list(range(args.main_seeds))
    t0 = time.time()

    runners = [
        ("1", lambda: study_component_ablation(cfg, res, tdir, fdir, cache,
                                               list(range(args.comp_seeds)), args.eps)),
        ("2", lambda: study_sensitivity(cfg, res, tdir, fdir, cache,
                                        list(range(args.sens_seeds)), args.eps,
                                        list(range(args.heat_seeds)), args.heat_eps)),
        ("3", lambda: study_robustness(cfg, res, tdir, fdir, cache,
                                       list(range(args.robust_seeds)), args.eps)),
        ("4", lambda: study_cross_attacker(cfg, res, tdir, fdir, main_seeds)),
        ("5", lambda: study_depth_saturation(cfg, res, tdir, fdir, cache,
                                             list(range(args.depth_seeds)), args.eps, args.steps)),
        ("6", lambda: study_scalability(cfg, res, tdir, fdir, cache,
                                        list(range(args.scale_seeds)), args.eps, args.steps)),
        ("7", lambda: study_latency(cfg, tdir, fdir)),
        ("8", lambda: study_significance(cfg, res, tdir, main_seeds)),
        ("9", lambda: study_extended_metrics(cfg, res, tdir, main_seeds)),
    ]
    for sid, fn in runners:
        if sid in args.studies:
            try:
                fn()
            except Exception:
                print(f"[study {sid} FAILED]\n" + traceback.format_exc())

    print(f"\nExtensive suite done in {(time.time()-t0)/60:.1f} min.")
    print(f"Tables  -> {tdir}")
    print(f"Figures -> {fdir}")


if __name__ == "__main__":
    main()

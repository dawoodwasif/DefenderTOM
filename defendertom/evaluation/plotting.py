"""Paper-ready plotting utilities.

Produces:
  - Training curves: mean with shaded std across seeds
  - Bar charts: mean with error bars across seeds
  - Heatmaps and scatter plots for ablations

All plots use a consistent color palette and AAAI-friendly typography
(black text on white, no transparency for print).

We avoid `%` in labels because that only renders correctly when matplotlib
is configured to use LaTeX. By default `text.usetex=False`, so `%` is fine.
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

# Consistent styling.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colors chosen to be distinguishable in grayscale.
PALETTE = {
    "PPO IRS": "#7F7F7F",
    "Hierarchical MARL": "#9467BD",
    "Hypergame": "#2CA02C",
    "Static Honeypot": "#8C564B",
    "Reactive MTD": "#E377C2",
    "Bayesian-Stackelberg": "#17BECF",
    "DefenderToM (K=1)": "#FF9896",
    "DefenderToM (K=2)": "#D62728",
    "DefenderToM (K=3)": "#8C1010",
    "Random": "#BCBD22",
    "Fixed schedule": "#17BECF",
    "Vacuity (DefenderToM)": "#D62728",
    "Evidential": "#D62728",
    "Particle filter": "#1F77B4",
    "Latent embedding": "#FF7F0E",
}


def _pad_to_same_length(seq_list: list[np.ndarray]) -> np.ndarray:
    """Pad shorter runs by their last value so they can be stacked."""
    L = max(len(s) for s in seq_list)
    out = np.zeros((len(seq_list), L))
    for i, s in enumerate(seq_list):
        out[i, : len(s)] = s
        if len(s) < L:
            out[i, len(s):] = s[-1]
    return out


def plot_training_curves(histories: dict[str, list[dict]], metric_key: str,
                         out_path: str | Path, ylabel: str | None = None,
                         title: str | None = None) -> None:
    """Multi-method training curves with mean ± std across seeds.

    histories: {method_name: [history_seed_0, history_seed_1, ...]}
               each history is the dict returned by train_agent().
    """
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for method, seed_runs in histories.items():
        if not seed_runs:
            continue
        # Each run has 'step' and metric_key.
        steps = seed_runs[0]["step"]
        values = _pad_to_same_length([np.asarray(r[metric_key]) for r in seed_runs])
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        color = PALETTE.get(method, None)
        ax.plot(steps[: len(mean)], mean, label=method, color=color, linewidth=1.5)
        ax.fill_between(steps[: len(mean)], mean - std, mean + std,
                        alpha=0.2, color=color, linewidth=0)
    ax.set_xlabel("Training steps")
    ax.set_ylabel(ylabel if ylabel else metric_key)
    if title:
        ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


def plot_grouped_bar(data: dict[str, dict[str, tuple[float, float]]],
                     out_path: str | Path,
                     ylabel: str = "Attacker success rate (%)",
                     title: str | None = None,
                     group_label: str = "Environment",
                     lower_is_better: bool = True) -> None:
    """Grouped bar chart.

    data: {group_name: {method_name: (mean, std)}}
    """
    data = {g: m for g, m in data.items() if m}
    if not data:
        print(f"[skip plot] no data for {out_path}")
        return
    groups = list(data.keys())
    methods = sorted(set().union(*(set(v.keys()) for v in data.values())))
    if not methods:
        print(f"[skip plot] no methods for {out_path}")
        return
    n_groups = len(groups)
    n_methods = len(methods)
    width = 0.8 / n_methods
    x = np.arange(n_groups)
    fig, ax = plt.subplots(figsize=(max(5.5, 1.2 * n_groups + 0.4 * n_methods), 3.8))
    for i, m in enumerate(methods):
        means = [data[g].get(m, (np.nan, 0.0))[0] for g in groups]
        stds = [data[g].get(m, (np.nan, 0.0))[1] for g in groups]
        color = PALETTE.get(m, None)
        ax.bar(x + i * width - 0.4 + width / 2, means, width,
               yerr=stds, capsize=3, label=m, color=color, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(group_label)
    if title:
        ax.set_title(title)
    ax.legend(loc="best", frameon=False, ncol=min(3, n_methods))
    ax.grid(True, axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


def plot_attacker_sweep(per_attacker: dict[str, dict[str, tuple[float, float]]],
                        out_path: str | Path,
                        ylabel: str = "Mission completion (%)",
                        title: str | None = None) -> None:
    """Plot one bar per (attacker, method)."""
    plot_grouped_bar(per_attacker, out_path, ylabel=ylabel, title=title,
                     group_label="Attacker type")


def plot_regret_vs_calibration(cal_errors: np.ndarray, regrets: np.ndarray,
                               out_path: str | Path,
                               theoretical_fit: bool = True) -> None:
    """Scatter regret vs. calibration error; overlay sqrt(eps) reference."""
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.scatter(cal_errors, regrets, color="#D62728", s=18, alpha=0.7,
               edgecolor="black", linewidth=0.4, label="empirical")
    if theoretical_fit and len(cal_errors) >= 3:
        # Fit y = a * sqrt(eps) + b.
        x = np.sqrt(np.maximum(cal_errors, 0))
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, regrets, rcond=None)
        xs = np.linspace(0, max(cal_errors) * 1.05, 100)
        ax.plot(xs, coef[0] * np.sqrt(xs) + coef[1], color="#333333",
                linestyle="--", linewidth=1.5,
                label=fr"$\sqrt{{\epsilon}}$ fit  (slope={coef[0]:.2f})")
    ax.set_xlabel(r"Belief calibration error $\epsilon_{\mathrm{cal}}$")
    ax.set_ylabel("Empirical regret")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


def plot_recursion_depth_ablation(by_depth: dict[int, dict[str, tuple[float, float]]],
                                  out_path: str | Path,
                                  ylabel: str = "Attacker success rate (%)",
                                  attacker_keys: list[str] | None = None) -> None:
    """Lines: one per attacker type; x = recursion depth K; y = metric.

    by_depth: {K: {attacker_name: (mean, std)}}
    """
    Ks = sorted(by_depth.keys())
    if attacker_keys is None:
        attacker_keys = list(next(iter(by_depth.values())).keys())
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    cmap = plt.get_cmap("viridis")
    for i, att in enumerate(attacker_keys):
        means = [by_depth[K][att][0] for K in Ks]
        stds = [by_depth[K][att][1] for K in Ks]
        color = cmap(i / max(len(attacker_keys) - 1, 1))
        ax.errorbar(Ks, means, yerr=stds, marker="o", capsize=3,
                    label=att, color=color, linewidth=1.5)
    ax.set_xlabel(r"Recursion depth $K$")
    ax.set_ylabel(ylabel)
    ax.set_xticks(Ks)
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


def plot_timing_ablation(efficacies: dict[str, tuple[float, float]],
                         out_path: str | Path) -> None:
    """Bar chart comparing deception timing rules."""
    methods = list(efficacies.keys())
    means = [efficacies[m][0] for m in methods]
    stds = [efficacies[m][1] for m in methods]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    colors = [PALETTE.get(m, "#888888") for m in methods]
    ax.bar(range(len(methods)), means, yerr=stds, capsize=4,
           color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("Deception efficacy (%)")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


def plot_sensitivity_heatmap(grid: np.ndarray, x_vals: list, y_vals: list,
                             out_path: str | Path,
                             x_label: str = r"$\tau_v$ (vacuity)",
                             y_label: str = r"$\tau_d$ (KL threshold)",
                             title: str = "Attacker success rate (%)") -> None:
    """Heatmap for two-parameter sensitivity analysis."""
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="RdYlGn_r")
    ax.set_xticks(range(len(x_vals)))
    ax.set_xticklabels([f"{v:.2f}" for v in x_vals])
    ax.set_yticks(range(len(y_vals)))
    ax.set_yticklabels([f"{v:.2f}" for v in y_vals])
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                    color="white" if grid[i, j] > grid.mean() else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_path)
    plt.close(fig)


def plot_compute_vs_performance(points: dict[str, tuple[float, float, float]],
                                out_path: str | Path,
                                xlabel: str = "Training wall-time (hours)",
                                ylabel: str = "Attacker success rate (%)") -> None:
    """Scatter: x = compute, y = performance, label = method.

    points: {method: (x, y_mean, y_std)}
    """
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    for m, (x, y, s) in points.items():
        ax.errorbar([x], [y], yerr=[s], fmt="o", capsize=4, markersize=8,
                    color=PALETTE.get(m, "#444444"), label=m,
                    markeredgecolor="black", markeredgewidth=0.5)
        ax.annotate(m, (x, y), textcoords="offset points", xytext=(6, 4),
                    fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    fig.savefig(out_path)
    plt.close(fig)


def save_json(obj: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else o)

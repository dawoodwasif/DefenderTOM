"""Evaluation metrics and statistical helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class AggregateMetrics:
    attacker_success_rate: float
    mission_completion_rate: float
    mean_defender_return: float
    std_defender_return: float
    mean_episode_length: float
    deception_efficacy: float
    obs_shaping_frac: float
    n_episodes: int
    mean_attacker_return: float = 0.0
    safety_coverage: float = 0.0        # % of critical nodes decoy-covered at end
    mean_time_to_defense: float = 0.0   # mean step of first protective decoy (lower=earlier)


def aggregate_episode_metrics(results: list) -> AggregateMetrics:
    """Aggregate over a list of EpisodeResult."""
    n = len(results)
    if n == 0:
        return AggregateMetrics(0, 0, 0, 0, 0, 0, 0, 0)
    asr = float(np.mean([r.attacker_succeeded for r in results]))
    mcr = float(np.mean([r.mission_completed for r in results]))
    rets = np.array([r.defender_return for r in results])
    lens = np.array([r.length for r in results])
    eff = float(np.mean([r.deception_efficacy for r in results]))
    osf = float(np.mean([
        r.num_obs_shaping / max(r.length, 1) for r in results
    ]))
    att_ret = float(np.mean([getattr(r, "attacker_return", 0.0) for r in results]))
    cov = float(np.mean([getattr(r, "safety_coverage_final", 0.0) for r in results]))
    # First-decoy step; episodes that never deploy count as full episode length.
    ttd = float(np.mean([
        (r.first_defense_step if getattr(r, "first_defense_step", -1) >= 0 else r.length)
        for r in results
    ]))
    return AggregateMetrics(
        attacker_success_rate=asr * 100.0,  # report as percentage
        mission_completion_rate=mcr * 100.0,
        mean_defender_return=float(rets.mean()),
        std_defender_return=float(rets.std()),
        mean_episode_length=float(lens.mean()),
        deception_efficacy=eff * 100.0,
        obs_shaping_frac=osf * 100.0,
        n_episodes=n,
        mean_attacker_return=att_ret,
        safety_coverage=cov * 100.0,
        mean_time_to_defense=ttd,
    )


def bootstrap_ci(values: np.ndarray | list[float], num_bootstrap: int = 1000,
                 ci: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Returns (mean, low, high) bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    boots = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(num_bootstrap)
    ])
    alpha = (1 - ci) / 2
    return float(arr.mean()), float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def compute_calibration_error(predicted_probs: np.ndarray,
                              true_labels: np.ndarray,
                              n_bins: int = 10) -> float:
    """Expected calibration error (ECE).

    predicted_probs: (N, C) probabilities over C classes.
    true_labels: (N,) integer class labels.
    """
    confidences = predicted_probs.max(axis=1)
    predictions = predicted_probs.argmax(axis=1)
    accuracies = (predictions == true_labels).astype(np.float32)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    N = len(true_labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences < hi if i < n_bins - 1 else confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / N) * abs(bin_acc - bin_conf)
    return float(ece)


def summarize_runs(per_seed_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Given a list of dicts (one per seed), return mean/std per key."""
    if not per_seed_metrics:
        return {}
    keys = set()
    for m in per_seed_metrics:
        keys.update(m.keys())
    summary = {}
    for k in keys:
        vals = [m.get(k) for m in per_seed_metrics if m.get(k) is not None]
        if not vals or any(not isinstance(v, (int, float, np.floating)) for v in vals):
            continue
        arr = np.array(vals, dtype=np.float64)
        summary[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n": int(len(arr)),
        }
    return summary

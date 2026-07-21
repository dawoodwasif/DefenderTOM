"""Evaluation orchestration: roll out trained agents against attacker suites."""
from __future__ import annotations

from typing import Any
import numpy as np
from tqdm import tqdm

from defendertom.attackers import make_attacker
from defendertom.training.runner import run_episode
from defendertom.evaluation.metrics import aggregate_episode_metrics, AggregateMetrics


def evaluate(env, defender, attacker, num_episodes: int = 100,
             max_episode_steps: int = 200, seed: int = 0) -> tuple[AggregateMetrics, list]:
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(num_episodes):
        r, _ = run_episode(
            env, defender, attacker,
            max_steps=max_episode_steps,
            training=False,
            collect_transitions=False,
            seed=int(rng.integers(1 << 30)),
        )
        results.append(r)
    return aggregate_episode_metrics(results), results


def evaluate_against_attackers(env, defender, attacker_names: list[str],
                               num_episodes: int = 100,
                               max_episode_steps: int = 200,
                               seed: int = 0,
                               verbose: bool = True) -> dict[str, AggregateMetrics]:
    """Evaluate one trained defender against several attacker types."""
    out = {}
    iterator = tqdm(attacker_names, desc="eval attackers") if verbose else attacker_names
    for i, name in enumerate(iterator):
        attacker = make_attacker(name, env, seed=seed + i)
        metrics, _ = evaluate(env, defender, attacker, num_episodes=num_episodes,
                              max_episode_steps=max_episode_steps,
                              seed=seed + i * 7919)
        out[name] = metrics
    return out

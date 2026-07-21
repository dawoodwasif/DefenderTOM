"""Shared experiment infrastructure: multi-seed runs and result aggregation."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
import numpy as np
import yaml

from defendertom.envs import make_env
from defendertom.agents import make_agent
from defendertom.attackers import make_attacker
from defendertom.training import train_agent, AttackerCurriculum
from defendertom.evaluation import evaluate_against_attackers, evaluate
from defendertom.evaluation.metrics import aggregate_episode_metrics, summarize_runs
from defendertom.utils import set_global_seed, get_logger

logger = get_logger("exp")


# ---------- Defaults ----------

DEFAULT_METHODS = ["ppo", "hierarchical_marl", "hypergame",
                   "defender_tom_k1", "defender_tom_k2", "defender_tom_k3"]

DEFAULT_ATTACKERS = ["level_0", "level_1", "level_2", "blackbox", "misspecified"]


def _label_for(method: str) -> str:
    return {
        "ppo": "PPO IRS",
        "hierarchical_marl": "Hierarchical MARL",
        "hypergame": "Hypergame",
        "static_honeypot": "Static Honeypot",
        "reactive_mtd": "Reactive MTD",
        "bayesian_stackelberg": "Bayesian-Stackelberg",
        "defender_tom_k1": "DefenderToM (K=1)",
        "defender_tom_k2": "DefenderToM (K=2)",
        "defender_tom_k3": "DefenderToM (K=3)",
    }.get(method, method)


def load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def build_agent(method: str, env, device: str = "cpu", seed: int = 0,
                belief_head: str = "evidential", entropy_coef: float | None = None,
                method_kwargs: dict[str, Any] | None = None) -> Any:
    """Convert a method label to a (name, kwargs) agent constructor call."""
    ek = {} if entropy_coef is None else {"entropy_coef": float(entropy_coef)}
    mk = dict(method_kwargs or {})
    if method == "ppo":
        return make_agent("ppo", env, device=device, seed=seed, **ek, **mk)
    if method == "hierarchical_marl":
        return make_agent("hierarchical_marl", env, device=device, seed=seed, **ek, **mk)
    if method == "hypergame":
        return make_agent("hypergame", env, device=device, seed=seed, **ek, **mk)
    if method in ("static_honeypot", "reactive_mtd", "bayesian_stackelberg"):
        return make_agent(method, env, device=device, seed=seed, **ek, **mk)
    if method.startswith("defender_tom"):
        mk.pop("recursion_depth", None)
        # Parse K from suffix.
        K = 2
        if method.endswith("_k1"):
            K = 1
        elif method.endswith("_k2"):
            K = 2
        elif method.endswith("_k3"):
            K = 3
        return make_agent("defender_tom", env, device=device, seed=seed,
                          recursion_depth=K, belief_head=belief_head, **ek, **mk)
    raise ValueError(f"Unknown method {method}")


def train_one_seed(method: str, env_name: str, env_kwargs: dict, cfg: dict,
                   seed: int, save_dir: str, total_steps: int | None = None) -> dict:
    """Train a single (method, seed) and save the checkpoint.

    Returns the training history dict.
    """
    set_global_seed(seed)
    env = make_env(env_name, **env_kwargs)
    agent = build_agent(method, env, device=cfg["experiment"]["device"], seed=seed,
                        entropy_coef=cfg.get("ppo", {}).get("entropy_coef"),
                        method_kwargs=cfg.get("defender_tom", {}) if method.startswith("defender_tom") else {})
    curriculum = AttackerCurriculum(cfg["curriculum"]["schedule"], seed=seed)
    total_steps = total_steps or cfg["curriculum"]["total_steps"]
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / "train.csv"
    t0 = time.time()
    history = train_agent(
        env, agent, curriculum,
        total_steps=total_steps,
        rollout_length=cfg["ppo"]["rollout_length"],
        max_episode_steps=cfg["env"]["max_episode_steps"],
        log_path=str(log_path),
        seed=seed,
    )
    train_time = time.time() - t0
    ckpt = save_dir / "agent.pt"
    agent.save(str(ckpt))
    # Save history as json for plotting.
    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, default=lambda x: float(x))
    with open(save_dir / "meta.json", "w") as f:
        json.dump({"method": method, "seed": seed, "train_time_s": train_time,
                   "env": env_name, "env_kwargs": env_kwargs,
                   "total_steps": total_steps}, f, indent=2)
    return history


def eval_one_seed(method: str, env_name: str, env_kwargs: dict, cfg: dict,
                  seed: int, save_dir: str,
                  attacker_names: list[str] | None = None,
                  episodes_per_attacker: int | None = None) -> dict[str, dict]:
    """Evaluate a previously trained (method, seed) against a suite of attackers."""
    env = make_env(env_name, **env_kwargs)
    agent = build_agent(method, env, device=cfg["experiment"]["device"], seed=seed,
                        entropy_coef=cfg.get("ppo", {}).get("entropy_coef"),
                        method_kwargs=cfg.get("defender_tom", {}) if method.startswith("defender_tom") else {})
    save_dir = Path(save_dir)
    ckpt = save_dir / "agent.pt"
    if ckpt.exists():
        agent.load(str(ckpt))
    else:
        logger.warning(f"Checkpoint not found at {ckpt}; using untrained agent.")
    attackers = attacker_names or DEFAULT_ATTACKERS
    eps = episodes_per_attacker or cfg["evaluation"]["episodes_per_attacker"]
    metrics = evaluate_against_attackers(env, agent, attackers,
                                         num_episodes=eps,
                                         max_episode_steps=cfg["env"]["max_episode_steps"],
                                         seed=seed * 31337,
                                         verbose=False)
    # Convert to plain dicts.
    out = {name: asdict(m) for name, m in metrics.items()}
    with open(save_dir / f"eval_{env_name}.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def aggregate_across_seeds(per_seed: dict[int, dict[str, dict]]) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate per-seed eval dicts into mean/std.

    per_seed: {seed: {attacker: {metric: value}}}
    Returns: {attacker: {metric: {"mean": x, "std": y, "n": k}}}
    """
    out: dict[str, dict[str, dict[str, float]]] = {}
    if not per_seed:
        return out
    attackers = set()
    for s in per_seed.values():
        attackers.update(s.keys())
    for att in attackers:
        out[att] = {}
        rows = [per_seed[s].get(att, {}) for s in per_seed]
        keys = set()
        for r in rows:
            keys.update(r.keys())
        for k in keys:
            vals = [r.get(k) for r in rows if isinstance(r.get(k), (int, float))]
            if not vals:
                continue
            arr = np.array(vals, dtype=np.float64)
            out[att][k] = {"mean": float(arr.mean()),
                           "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                           "n": int(len(arr))}
    return out


def add_common_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--config", default=None, help="Path to config YAML")
    p.add_argument("--out-dir", default="results", help="Output directory")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                   help="Random seeds to run")
    p.add_argument("--envs", nargs="+", default=["can_defender", "cage4"],
                   help="Environments to run on")
    p.add_argument("--steps", type=int, default=None,
                   help="Override total training steps")
    p.add_argument("--eval-episodes", type=int, default=None,
                   help="Override episodes per evaluation attacker")
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                   help="Methods to include")
    p.add_argument("--device", default=None, help="Override device")
    p.add_argument("--smoke", action="store_true",
                   help="Quick smoke test: tiny steps/episodes")
    return p


def apply_smoke_test(args, cfg: dict) -> tuple[Any, dict]:
    if args.smoke:
        args.seeds = args.seeds[:2]
        args.steps = 2000
        args.eval_episodes = 20
        cfg["ppo"]["rollout_length"] = 256
    if args.steps is not None:
        cfg["curriculum"]["total_steps"] = args.steps
    if args.eval_episodes is not None:
        cfg["evaluation"]["episodes_per_attacker"] = args.eval_episodes
    if args.device is not None:
        cfg["experiment"]["device"] = args.device
    # Auto-fallback to CPU if requested device is cuda but not available.
    if cfg["experiment"].get("device", "cpu").startswith("cuda"):
        try:
            import torch
            if not torch.cuda.is_available():
                logger.warning("CUDA requested but not available; falling back to CPU.")
                cfg["experiment"]["device"] = "cpu"
        except ImportError:
            cfg["experiment"]["device"] = "cpu"
    return args, cfg

"""Training and episode-rollout utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from tqdm import tqdm

from defendertom.agents.base import Transition
from defendertom.training.curriculum import AttackerCurriculum
from defendertom.utils.logging import MetricLogger, get_logger


logger = get_logger(__name__)


@dataclass
class EpisodeResult:
    defender_return: float
    attacker_return: float
    length: int
    terminated: bool
    truncated: bool
    mission_completed: bool
    attacker_succeeded: bool
    num_obs_shaping: int
    deception_efficacy: float
    info_trace: list[dict[str, Any]]
    safety_coverage_final: float = 0.0   # fraction of critical nodes decoy-covered at end
    first_defense_step: int = -1         # first step a protective decoy was placed (-1=never)


def run_episode(env, defender, attacker, max_steps: int = 200,
                training: bool = False, collect_transitions: bool = False,
                seed: int | None = None) -> tuple[EpisodeResult, list[Transition]]:
    d_obs, a_obs = env.reset(seed=seed)
    defender.reset_episode()
    attacker.reset()
    transitions: list[Transition] = []
    d_return = 0.0
    a_return = 0.0
    obs_shaping_count = 0
    deception_hit_targets: set[int] = set()
    info_trace = []
    last_attacker_belief_target_aligned = False

    for t in range(max_steps):
        d_action, d_info = defender.act(d_obs, training=training)
        a_action = attacker.act(a_obs)
        step = env.step(d_action, a_action)
        d_return += step.defender_reward
        a_return += step.attacker_reward
        info_trace.append({**step.info, "d_action": d_action, "a_action": a_action,
                           **{k: v for k, v in d_info.items() if k != "alpha_snapshot"}})

        # Deception efficacy: count each deployed decoy/deception as successful
        # at most once. The old implementation counted repeated attacker hits
        # on the same decoy, which could inflate efficacy above 100%.
        decoy_target = step.info.get("decoy_exploit")
        if decoy_target is None:
            decoy_target = step.info.get("decoy_hit")
        if decoy_target is not None:
            try:
                deception_hit_targets.add(int(decoy_target))
            except (TypeError, ValueError):
                deception_hit_targets.add(-1)

        if d_info.get("is_obs_shaping"):
            obs_shaping_count += 1

        if collect_transitions:
            transitions.append(Transition(
                obs=d_obs.copy(),
                action=d_action,
                reward=step.defender_reward,
                next_obs=step.defender_obs.copy(),
                terminated=step.terminated,
                done=bool(step.terminated or step.truncated),  # v3: true episode boundary
                log_prob=d_info.get("log_prob", 0.0),
                value=d_info.get("value", 0.0),
                info=d_info,
            ))

        attacker.observe_step(step.attacker_obs, step.attacker_reward, step.terminated)
        # Hypergame defender can update its belief from attacker action.
        if hasattr(defender, "observe_attacker"):
            defender.observe_attacker(a_action)
        d_obs, a_obs = step.defender_obs, step.attacker_obs

        if step.terminated or step.truncated:
            break

    # Mission/attack outcomes.
    last_info = info_trace[-1] if info_trace else {}
    attacker_succeeded = bool(last_info.get("any_safety_compromised", False) or
                              last_info.get("crown_jewel_compromised", False))
    mission_completed = (
        last_info.get("mission_progress", 0.0) >= 1.0
        and not attacker_succeeded
    )
    efficacy = (
        min(len(deception_hit_targets), obs_shaping_count) / max(obs_shaping_count, 1)
        if obs_shaping_count > 0 else 0.0
    )

    # Extra metrics: safety-critical coverage at episode end and how early the
    # first protective decoy was deployed (anticipation). These read the shared
    # CAN-layout env state (is_safety_critical/is_critical + is_decoy) and the
    # decoy action indices (first half of the obs-shaping actions).
    safety_coverage_final = 0.0
    crit = getattr(env, "is_safety_critical", None)
    if crit is None:
        crit = getattr(env, "is_critical", None)
    dec = getattr(env, "is_decoy", None)
    if crit is not None and dec is not None:
        crit = np.asarray(crit, dtype=bool)
        dec = np.asarray(dec, dtype=bool)
        if crit.shape == dec.shape and crit.sum() > 0:
            safety_coverage_final = float((crit & dec).sum()) / float(crit.sum())
    first_defense_step = -1
    try:
        obs_actions = list(env.obs_shaping_actions)
        decoy_set = set(obs_actions[: max(1, len(obs_actions) // 2)])
        for i, rec in enumerate(info_trace):
            if rec.get("d_action") in decoy_set:
                first_defense_step = i
                break
    except Exception:
        pass

    result = EpisodeResult(
        defender_return=d_return,
        attacker_return=a_return,
        length=t + 1,
        terminated=step.terminated,
        truncated=step.truncated,
        mission_completed=mission_completed,
        attacker_succeeded=attacker_succeeded,
        num_obs_shaping=obs_shaping_count,
        deception_efficacy=efficacy,
        info_trace=info_trace,
        safety_coverage_final=safety_coverage_final,
        first_defense_step=first_defense_step,
    )
    return result, transitions


def train_agent(env, agent, curriculum: AttackerCurriculum, total_steps: int,
                rollout_length: int = 2048, max_episode_steps: int = 200,
                log_path: str | None = None, eval_every: int = 50_000,
                seed: int = 0) -> dict[str, list]:
    """Standard PPO training loop with curriculum-sampled attackers.

    Returns a dict of training metrics (lists, one per rollout update).
    """
    rng = np.random.default_rng(seed)
    metrics_log = MetricLogger(log_path) if log_path else None
    history = {
        "step": [], "defender_return": [], "attacker_succ_rate": [],
        "deception_efficacy": [], "obs_shaping_frac": [],
        "pi_loss": [], "v_loss": [], "entropy": [],
        "kl_to_target": [], "evidential_loss": [],
    }

    step = 0
    pbar = tqdm(total=total_steps, desc="train")
    while step < total_steps:
        # Build a rollout of approximately `rollout_length` transitions.
        rollout_transitions: list[Transition] = []
        episode_returns = []
        attacker_succ = []
        eff = []
        shaping_frac = []
        while len(rollout_transitions) < rollout_length:
            attacker = curriculum.make_attacker(env)
            result, trans = run_episode(
                env, agent, attacker,
                max_steps=max_episode_steps,
                training=True,
                collect_transitions=True,
                seed=int(rng.integers(1 << 30)),
            )
            rollout_transitions.extend(trans)
            episode_returns.append(result.defender_return)
            attacker_succ.append(float(result.attacker_succeeded))
            eff.append(result.deception_efficacy)
            if result.length > 0:
                shaping_frac.append(result.num_obs_shaping / result.length)

        # PPO update.
        train_metrics = agent.update(rollout_transitions[:rollout_length])

        step += len(rollout_transitions[:rollout_length])
        curriculum.advance(len(rollout_transitions[:rollout_length]))

        # Bookkeeping.
        history["step"].append(step)
        history["defender_return"].append(float(np.mean(episode_returns)))
        history["attacker_succ_rate"].append(float(np.mean(attacker_succ)))
        history["deception_efficacy"].append(float(np.mean(eff)))
        history["obs_shaping_frac"].append(float(np.mean(shaping_frac) if shaping_frac else 0.0))
        for k in ["pi_loss", "v_loss", "entropy", "kl_to_target", "evidential_loss"]:
            history[k].append(float(train_metrics.get(k, np.nan)))

        if metrics_log:
            metrics_log.log(step=step,
                            return_mean=history["defender_return"][-1],
                            attacker_succ=history["attacker_succ_rate"][-1],
                            deception_efficacy=history["deception_efficacy"][-1],
                            obs_shaping_frac=history["obs_shaping_frac"][-1],
                            **train_metrics)
        pbar.update(len(rollout_transitions[:rollout_length]))
        pbar.set_postfix({"ret": f"{history['defender_return'][-1]:.2f}",
                          "succ": f"{history['attacker_succ_rate'][-1]:.2f}",
                          "att": curriculum.current_attacker_name()})
    pbar.close()
    if metrics_log:
        metrics_log.close()
    return history
